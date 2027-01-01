"""Load an approved source-matched fit and infer at a verified forecast origin."""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from hashlib import sha256
from math import exp, isfinite
from pathlib import Path
from re import fullmatch
from urllib.parse import parse_qs, urlsplit

from atmosiq.domain import CALM_WIND_LIMIT
from atmosiq.forecast import ModelUnavailable, Routing, bounded_value, time_key
from atmosiq.operational_cohort import (
    INTERPRETATION,
    Feed,
    ForecastOrigin,
    PersistenceBlend,
    compare_operational_baselines,
    comparison_rows,
    fit_persistence_blend,
    qualification_cohort,
    read_captured_uv_and_aqi,
    read_gfs_point,
    read_native_icon_rain_probability,
)
from atmosiq.publication import canonical, digest
from atmosiq.targets import HORIZONS, OUTPUTS, Label, Split
from atmosiq.time import HOUR, timestamp, utc_hour

MODEL = "operational_blend"
PENDING_MODEL = "operational_pending"
FILE = "operational-model.json"
BASELINES = ("issued_provider", "same_hour_persistence")
IDENTIFIER = r"[A-Za-z0-9_.-]{1,48}"
METRICS = dict.fromkeys(OUTPUTS, "rmse") | {
    "wind_direction_10m": "circular_rmse",
    "rain_probability": "brier",
    "precipitation": "wet_dry_balanced_mse",
}


def is_digest(value):
    return isinstance(value, str) and bool(fullmatch(r"[a-f0-9]{64}", value))


def exact_time(value):
    instant = timestamp(value)
    if time_key(instant) != value:
        raise ValueError("expected a canonical UTC instant")
    return instant


def read_operational_origin(issue, capture, capture_sha, *, gfs=None, ensemble=None):
    """Decode the original slot capture and optional supplemental acquisition receipts."""
    origin = read_captured_uv_and_aqi(capture, capture_sha)
    if (origin.issue, origin.cutoff) != (issue.issue, issue.cutoff):
        raise ValueError("capture differs from the pipeline issue and cutoff")
    runs = dict(origin.runs)
    if gfs is not None:
        raw, receipt = gfs
        requested = timestamp(receipt["requested_at_utc"])
        received = timestamp(receipt["actual_received_at_utc"])
        if (
            not issue.issue <= requested <= received < issue.issue + HOUR
            or not 0 < len(raw) == receipt["bytes"] <= 128 * 1024
        ):
            raise ValueError("GFS point response lies outside its receipt or slot budget")
        runs.update(read_gfs_point(raw, received, receipt["response_sha256"]))
    if ensemble is not None:
        rain = read_native_icon_rain_probability(*ensemble)
        if rain.issue != issue.issue:
            raise ValueError("native ensemble response belongs to another issue")
        runs["rain_probability"] = [rain]
    return ForecastOrigin(origin.issue, origin.cutoff, runs)


def read_opla_observations(raw, receipt, *, humidity_reference=False):
    """Bind measured exact-hour Lahore Airport targets to their actual retrieval cutoff."""
    url = urlsplit(receipt["url"])
    params = parse_qs(url.query, strict_parsing=True)
    received = timestamp(receipt["actual_received_at_utc"])
    requested = timestamp(receipt["requested_at_utc"])
    checksum = sha256(raw).hexdigest()
    hours = params.get("hours", [])
    if (
        (url.scheme, url.netloc, url.path, url.fragment)
        != ("https", "aviationweather.gov", "/api/data/metar", "")
        or set(params) != {"ids", "format", "hours"}
        or params["ids"] != ["OPLA"]
        or params["format"] != ["json"]
        or len(hours) != 1
        or not hours[0].isascii()
        or not hours[0].isdecimal()
        or not 0 < int(hours[0]) <= 48
        or receipt["http_status"] != 200
        or not requested <= received
        or not 0 < len(raw) == receipt["bytes"] <= 128 * 1024
        or checksum != receipt["sha256"]
    ):
        raise ValueError("OPLA receipt differs from the approved station product")
    records = json.loads(raw)
    if not isinstance(records, list) or (
        "reports" in receipt and len(records) != receipt["reports"]
    ):
        raise ValueError("OPLA response count differs from the receipt")
    labels = {}
    for record in records:
        if (
            not isinstance(record, dict)
            or record.get("icaoId") != "OPLA"
            or not record.get("rawOb")
        ):
            raise ValueError("expected an original Lahore Airport METAR")
        if type(record.get("obsTime")) is not int:
            raise ValueError("expected an integer station observation timestamp")
        observed = datetime.fromtimestamp(record["obsTime"], UTC)
        if observed > received:
            raise ValueError("station observation postdates its receipt")
        if observed != utc_hour(observed):
            continue
        knots, degrees = record.get("wspd"), record.get("wdir")
        speed = (
            bounded_value("wind_speed_10m", knots * 1.852) if type(knots) in (int, float) else None
        )
        direction = (
            degrees % 360
            if speed is not None
            and speed >= CALM_WIND_LIMIT
            and type(degrees) in (int, float)
            and 0 <= degrees <= 360
            else None
        )
        fields = [
            ("temperature_2m", bounded_value("temperature_2m", record.get("temp"))),
            ("wind_speed_10m", speed),
            ("wind_direction_10m", direction),
        ]
        if humidity_reference:
            temperature = bounded_value("temperature_2m", record.get("temp"))
            dewpoint = bounded_value("temperature_2m", record.get("dewp"))
            if temperature is not None and dewpoint is not None and dewpoint <= temperature:
                # The ratio of saturation vapor pressures uses measured temperatures in °C.
                humidity = 100 * exp(
                    17.67 * dewpoint / (dewpoint + 243.5)
                    - 17.67 * temperature / (temperature + 243.5)
                )
                fields.append(("relative_humidity_2m", humidity))
        for output, value in fields:
            if value is None:
                continue
            key = output, observed
            exact = output != "relative_humidity_2m"
            entry = Label(
                value,
                "noaa_awc_opla_metar" if exact else "noaa_awc_opla_metar_dewpoint_rh",
                "airport_station" if exact else "airport_station_derived",
                "measured" if exact else "reference_only",
                received,
            )
            if key in labels and labels[key][0] != entry:
                raise ValueError("conflicting station observations for the same hour")
            labels[key] = entry, checksum
    return labels


def opla_history(receipts):
    """Keep the earliest genuine receipt, rejecting conflicting simultaneous revisions."""
    timeline = {}
    for raw, receipt in sorted(
        receipts, key=lambda item: timestamp(item[1]["actual_received_at_utc"])
    ):
        for key, entry in read_opla_observations(raw, receipt).items():
            known = timeline.get(key)
            if known and known[0].available_at == entry[0].available_at and known[0] != entry[0]:
                raise ValueError("conflicting OPLA values at the same availability time")
            timeline.setdefault(key, entry)
    return timeline


@dataclass(frozen=True)
class RegistryPin:
    """Deployment configuration reviewed independently of the Registry package."""

    name: str
    version: int
    size: int
    sha256: str
    comparison_sha256: str
    minimum_fit_per_horizon: int
    minimum_comparison_per_horizon: int
    outputs: tuple[str, ...] = tuple(OUTPUTS)

    def __post_init__(self):
        if (
            not fullmatch(r"atmosiq_operational_[a-z0-9_]{1,48}", self.name)
            or type(self.version) is not int
            or self.version < 1
            or type(self.size) is not int
            or not 0 < self.size <= 1_000_000
            or not is_digest(self.sha256)
            or not is_digest(self.comparison_sha256)
            or not self.outputs
            or self.outputs != tuple(output for output in OUTPUTS if output in self.outputs)
            or any(
                type(n) is not int or n < 2
                for n in (
                    self.minimum_fit_per_horizon,
                    self.minimum_comparison_per_horizon,
                )
            )
        ):
            raise ValueError("expected an independently reviewed operational Registry pin")

    @property
    def path(self):
        return f"Models/{self.name}/{self.version}/Files/{FILE}"

    @property
    def routing(self):
        routes = {output: MODEL if output in self.outputs else PENDING_MODEL for output in OUTPUTS}
        return Routing(routes, dict.fromkeys(routes.values(), self.sha256))

    @classmethod
    def deserialize(cls, data):
        fields = json.loads(data)
        if not isinstance(fields, dict):
            raise ValueError("expected a structured operational Registry pin")
        if "outputs" in fields:
            fields["outputs"] = tuple(fields["outputs"])
        return cls(**fields)


def operational_plan(path):
    """Load a reviewed capture and Registry selection with receipt files beside the plan."""
    root = path.resolve().parent

    def read(name, limit):
        if not isinstance(name, str) or not fullmatch(r"[a-zA-Z0-9_.-]{1,120}", name):
            raise ValueError("expected a file name inside the reviewed operational package")
        target = (root / name).resolve(strict=True)
        if target.parent != root:
            raise ValueError("operational evidence file lies outside the reviewed package")
        with target.open("rb") as source:
            data = source.read(limit + 1)
        if not 0 < len(data) <= limit:
            raise ValueError("operational evidence exceeds its byte limit")
        return data

    def received(files):
        if not isinstance(files, list) or len(files) != 2:
            raise ValueError("expected the original response and its acquisition receipt")
        return read(files[0], 128 * 1024), json.loads(read(files[1], 16 * 1024))

    plan = json.loads(read(Path(path).name, 16 * 1024))
    if (
        not isinstance(plan, dict)
        or plan.keys()
        != {"schema_version", "registry", "capture_sha256", "gfs", "ensemble", "opla"}
        or plan["schema_version"] != 1
        or not is_digest(plan["capture_sha256"])
        or not isinstance(plan["opla"], list)
        or len(plan["opla"]) > 32
    ):
        raise ValueError("invalid reviewed operational plan")
    pin = RegistryPin.deserialize(canonical(plan["registry"]))
    gfs = None if plan["gfs"] is None else received(plan["gfs"])
    ensemble = None if plan["ensemble"] is None else received(plan["ensemble"])
    observations = opla_history(received(files) for files in plan["opla"])
    return pin, plan["capture_sha256"], lambda _issue: (gfs, ensemble, observations)


def model_state(output, state, pin, comparison_start):
    feed = state["feed"]
    grid = tuple(feed["grid"])
    if (
        len(grid) != 2
        or any(type(x) not in (int, float) or not isfinite(x) for x in grid)
        or not (-90 <= grid[0] <= 90 and -180 <= grid[1] <= 180)
        or not all(fullmatch(IDENTIFIER, feed[name]) for name in ("product", "version"))
        or feed["interpretation"] != INTERPRETATION[output]
        or feed["timing"] not in ("identified_cycle", "received_projection")
        or not fullmatch(IDENTIFIER, state["label_source"])
    ):
        raise ValueError("incompatible operational input or target definition")
    weights, counts = tuple(state["weights"]), tuple(state["fit_counts"])
    trained_from, frozen = exact_time(state["fit_start"]), exact_time(state["frozen_at"])
    if (
        not trained_from < frozen <= comparison_start
        or len(weights) != len(HORIZONS)
        or len(counts) != len(HORIZONS)
        or any(type(w) not in (int, float) or not 0 <= w <= 1 for w in weights)
        or any(type(n) is not int or n < pin.minimum_fit_per_horizon for n in counts)
    ):
        raise ValueError("fit does not satisfy the pinned chronological support policy")
    return PersistenceBlend(
        output, Feed(**{**feed, "grid": grid}), state["label_source"], frozen, weights, counts
    )


def comparison_evidence(rows, models):
    """Report promotion inputs from paired held-out keys without changing the fitted models."""
    comparison = compare_operational_baselines(rows, candidates=models)
    names = {name: name for name in BASELINES} | {MODEL: "persistence_blend"}
    output_reports = {}
    for output in models:
        evidence = comparison[output]
        metric = METRICS[output]
        horizons = []
        for horizon in HORIZONS:
            cell = evidence["horizons"][horizon]
            count = cell["paired"]["persistence_blend"]["count"]
            scores = {"count": count}
            if output in ("precipitation", "rain_probability"):
                share = cell["event_prevalence"]["paired"]
                scores["wet_count"] = round(share * count) if share is not None else 0
            for key, name in names.items():
                if output == "precipitation":
                    strata = cell["paired_precipitation"][name]
                    wet, dry = (strata[group]["scores"]["rmse"] for group in ("wet", "dry"))
                    scores[key] = None if wet is None or dry is None else (wet**2 + dry**2) / 2
                else:
                    scores[key] = cell["paired"][name]["scores"][
                        "brier" if metric == "brier" else "rmse"
                    ]
            horizons.append(scores)
        output_reports[output] = {"metric": metric, "horizons": horizons}
    return comparison, output_reports


def prepare_operational_candidate(
    origins,
    splits,
    observed_by,
    feeds,
    labels,
    label_sources,
    *,
    fit_minimum,
    comparison_minimum,
    requested_outputs=tuple(OUTPUTS),
):
    """Build a reviewable package only after every output clears a causal evaluation gate."""
    if any(type(n) is not int or n < 2 for n in (fit_minimum, comparison_minimum)):
        raise ValueError("declare minimum fit and comparison support before evaluation")
    if not requested_outputs or requested_outputs != tuple(
        output for output in OUTPUTS if output in requested_outputs
    ):
        raise ValueError("declare the exact output subset before qualification")
    rows, excluded = qualification_cohort(
        origins, splits, observed_by, feeds, labels, label_sources
    )
    partitions = {split.name: split for split in splits}
    report = {
        "availability": "verified",
        "requested_outputs": requested_outputs,
        "observed_by": time_key(observed_by),
        "partitions": {
            name: [time_key(part.start), time_key(part.end)] for name, part in partitions.items()
        },
        "minimum_fit_per_horizon": fit_minimum,
        "minimum_comparison_per_horizon": comparison_minimum,
        "excluded_origins": {time_key(key): reason for key, reason in excluded.items()},
        "outputs": {},
    }
    models, states = {}, {}
    for output in OUTPUTS:
        phase = "calibration" if output == "rain_probability" else "fit"
        split = partitions[phase]
        fit = [row for row in rows if row["output"] == output and row["partition"] == phase]
        available = [
            row
            for row in fit
            if all(
                row[field] is not None
                for field in (
                    "provider",
                    "same_hour_persistence",
                    "target",
                )
            )
        ]
        counts = [sum(row["horizon"] == h for row in available) for h in HORIZONS]
        result = {"fit_partition": phase, "fit_counts": counts, "status": "insufficient"}
        report["outputs"][output] = result
        compared = [
            row
            for row in rows
            if row["output"] == output
            and row["partition"] == "comparison"
            and all(
                row[field] is not None
                for field in (
                    "provider",
                    "same_hour_persistence",
                    "target",
                )
            )
        ]
        result["mature_common_counts"] = [
            sum(row["horizon"] == h for row in compared) for h in HORIZONS
        ]
        if min(counts) < fit_minimum or min(result["mature_common_counts"]) < comparison_minimum:
            result["reason"] = "insufficient_common_keys"
            continue
        try:
            model = fit_persistence_blend(
                fit,
                output=output,
                feed=feeds[output],
                label_source=label_sources[output],
                frozen_at=split.end,
                minimum_origins=fit_minimum,
            )
        except ValueError as error:
            result["reason"] = str(error)
            continue
        result["status"] = "fitted"
        states[output] = {
            "feed": asdict(model.feed),
            "label_source": model.label_source,
            "fit_start": time_key(split.start),
            "frozen_at": time_key(model.frozen_at),
            "weights": model.weights,
            "fit_counts": model.fit_counts,
        }
        models[output] = model
    scores, comparison = comparison_evidence(rows, models)
    holdout = partitions["comparison"]
    # Bind the independent outcomes and forecast identities separately from the fit state.
    pairs = []
    for row in rows:
        if row["partition"] != "comparison" or row["target"] is None:
            continue
        pairs.append(
            {
                "issue": time_key(row["issue"]),
                "output": row["output"],
                "horizon": row["horizon"],
                "feature_sha256": row["forecast_sha256"],
                "feature_received_at": time_key(row["forecast_received_at"])
                if row["forecast_received_at"] is not None
                else None,
                "target_source": row["label_source"],
                "target_available_at": time_key(row["target_available_at"]),
                "target": row["target"],
                "provider": row["provider"],
                "same_hour_persistence": row["same_hour_persistence"],
            }
        )
    report["comparison"] = comparison
    report["scores_by_horizon"] = scores
    report["comparison_pairs_sha256"] = digest(pairs)
    for output, score in comparison.items():
        status = report["outputs"][output]
        try:
            validate_comparison(output, score, comparison_minimum)
        except ValueError as error:
            status.update(status="unqualified", reason=str(error))
        else:
            status["status"] = "candidate_ready"
    if observed_by < holdout.end:
        report["status"] = "comparison_window_open"
        return None, report
    if any(
        report["outputs"][output]["status"] != "candidate_ready" for output in requested_outputs
    ):
        return None, report
    return {
        "schema_version": 1,
        "mode": "operational",
        "availability": "verified",
        "comparison_sha256": digest(report),
        "comparison_start": time_key(holdout.start),
        "comparison_end": time_key(holdout.end),
        "qualified_at": time_key(observed_by),
        "comparison": {output: comparison[output] for output in requested_outputs},
        "models": {output: states[output] for output in requested_outputs},
    }, report


def validate_comparison(output, comparison, minimum):
    """Require shared-key evidence, including +24h, before a fit can be routed."""
    scores = comparison["horizons"]
    if comparison["metric"] != METRICS[output] or len(scores) != len(HORIZONS):
        raise ValueError("comparison evidence must use the output metric at every horizon")
    names = (*BASELINES, MODEL)
    expected = {"count", *names}
    totals = dict.fromkeys(names, 0.0)
    for score in scores:
        required = expected
        if output in ("precipitation", "rain_probability"):
            required = expected | {"wet_count"}
        if (
            score.keys() != required
            or type(score["count"]) is not int
            or score["count"] < minimum
            or any(
                type(score[k]) not in (int, float) or not isfinite(score[k]) or score[k] < 0
                for k in names
            )
        ):
            raise ValueError("insufficient finite paired comparison evidence")
        if "wet_count" in score and (
            type(score["wet_count"]) is not int or not 0 < score["wet_count"] < score["count"]
        ):
            raise ValueError("wet and dry cases are both required for precipitation assessment")
        for name in names:
            totals[name] += score[name]
    if any(
        totals[MODEL] >= totals[name] or scores[-1][MODEL] >= scores[-1][name] for name in BASELINES
    ):
        raise ValueError("fit has not improved on both baselines overall and at +24h")


@dataclass(frozen=True)
class OperationalModel:
    pin: RegistryPin
    models: dict
    qualified_at: datetime

    def predictors(self, issue, origin, observed):
        """Bind provider replicas and dated observation receipts to this issue only."""
        if (origin.issue, origin.cutoff) != (issue.issue, issue.cutoff):
            raise ValueError("source evidence belongs to a different forecast origin")
        if issue.cutoff < self.qualified_at:
            raise ValueError("forecast issue predates model qualification")
        # Include only causal labels. Future observations and their provenance never reach
        # the candidate, even when the source loader holds later verified revisions.
        labels = {}
        for key, (label, checksum) in observed.items():
            if not isinstance(label, Label):
                raise ValueError("observation must carry its maturity and source metadata")
            if label.usable(issue.cutoff):
                if not is_digest(checksum):
                    raise ValueError("an available observation is missing its verified digest")
                labels[key] = label
        rows = comparison_rows(
            issue.issue,
            issue.cutoff,
            Split("inference", issue.issue, issue.issue + 25 * HOUR),
            issue.cutoff,
            {output: model.feed for output, model in self.models.items()},
            {output: runs for output, runs in origin.runs.items() if output in self.models},
            labels,
            {output: model.label_source for output, model in self.models.items()},
            outputs=self.models,
        )
        predictions = {output: ({}, {}) for output in OUTPUTS}
        for row in rows:
            output, horizon = row["output"], row["horizon"]
            model = self.models[output]
            value = model.predict(row)
            if value is None:
                continue
            label, checksum = observed[output, row["valid"] - 24 * HOUR]
            values, references = predictions[output]
            values[horizon] = value
            references[horizon] = (
                f"operational-input:{model.feed.product}:"
                f"{time_key(row['forecast_received_at'])}:{row['forecast_sha256']}",
                f"operational-observation:{time_key(label.available_at)}:{checksum}",
            )

        def predict(output, inputs):
            if inputs.issue != issue:
                raise ValueError("candidate was loaded for a different issue")
            values, references = predictions[output]
            if not values:
                raise ModelUnavailable("missing_source_matched_inputs")
            return dict(values), dict(references)

        return {(MODEL, self.pin.sha256): predict}


def load_operational_registry(pin, registry, download):
    """Read the exact approved Registry version and a bounded JSON artifact."""
    return load_operational_artifact(pin, read_registry_artifact(pin, registry, download))


def read_registry_artifact(pin, registry, download):
    model = registry.get_model(pin.name, version=pin.version)
    if model is None or (model.name, model.version) != (pin.name, pin.version):
        raise ValueError("approved Registry model version is absent")
    return download(pin.path, pin.size, pin.sha256)


def load_operational_artifact(pin, raw):
    if not isinstance(raw, bytes) or len(raw) != pin.size or sha256(raw).hexdigest() != pin.sha256:
        raise ValueError("operational Registry artifact checksum mismatch")
    try:
        package = json.loads(raw)
        if (
            canonical(package) != raw
            or package["schema_version"] != 1
            or package["mode"] != "operational"
            or package["comparison_sha256"] != pin.comparison_sha256
            or package["models"].keys() != set(pin.outputs)
            or package["comparison"].keys() != set(pin.outputs)
        ):
            raise ValueError("Registry package differs from the reviewed operational scope")
        start = exact_time(package["comparison_start"])
        end = exact_time(package["comparison_end"])
        qualified = exact_time(package["qualified_at"])
        if not start + 24 * HOUR < end <= qualified or package["availability"] != "verified":
            raise ValueError("qualification requires a mature verified comparison period")
        models = {}
        for output in pin.outputs:
            validate_comparison(
                output, package["comparison"][output], pin.minimum_comparison_per_horizon
            )
            models[output] = model_state(output, package["models"][output], pin, start)
    except (AttributeError, KeyError, TypeError, OverflowError) as error:
        raise ValueError("invalid operational Registry package schema") from error
    return OperationalModel(pin, models, qualified)


def read_operational_registry_artifact(pin):
    """Connect through the existing authenticated read-only Hopsworks path."""
    import hopsworks

    from atmosiq.feature_store import _store_stage, quiet_sdk_output
    from atmosiq.prospective import _connect
    from atmosiq.qualification import pinned_download

    with quiet_sdk_output(close_connection=True):
        _, client = _connect()
        with _store_stage("operational_registry_lookup"):
            registry = hopsworks.get_current_project().get_model_registry()
            raw = read_registry_artifact(
                pin,
                registry,
                lambda path, size, digest: pinned_download(
                    client, path, size, digest, stage="operational_registry_artifact"
                ),
            )
            load_operational_artifact(pin, raw)
            return raw

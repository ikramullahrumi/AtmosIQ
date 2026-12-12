"""Fit Lahore baselines and report retrospective validation on a frozen archive."""

import argparse
import csv
import gzip
import io
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from atmosiq.baselines import (
    MIN_SAMPLES,
    PERSISTENCE_HOURS,
    POLICY_VERSION,
    fit_climatology,
    issue_hours,
    persistence,
    proxy_counts,
    proxy_targets,
)
from atmosiq.benchmarks import archive_reference, publish, stage_at
from atmosiq.domain import CALM_WIND_LIMIT, RAIN_EVENT_MM
from atmosiq.evaluation import (
    AGGREGATION,
    DIRECTION,
    RAIN,
    ForecastKey,
    aggregate_horizons,
    evaluate_group,
    scientific_summary,
)
from atmosiq.ingestion.storage import write_snapshot
from atmosiq.protocol import PROTOCOL, TRACKS
from atmosiq.solar import constrain_uv
from atmosiq.targets import HORIZONS, OUTPUTS, SPLITS, load_archive
from atmosiq.time import timestamp, utc_key

VALIDATION = SPLITS[1]
MODELS = ("climatology", "persistence")


def validation_report(targets: dict, fit, csv_file, *, comparison=None) -> dict:
    writer = csv.writer(csv_file, lineterminator="\n")
    writer.writerow(
        [
            "location",
            "issue_hour_utc",
            "horizon_hours",
            "valid_time_utc",
            "output",
            "proxy_target",
            "climatology",
            "climatology_group",
            "persistence",
        ]
    )
    outputs = {}
    for output in OUTPUTS:
        horizons = {}
        for horizon in HORIZONS:
            references = {}
            predictions = {name: {} for name in MODELS}
            for hour in issue_hours(comparison or VALIDATION, horizon):
                key = ForecastKey(hour, output, horizon)
                observed = targets.get(key.valid_time, {}).get(output)
                climate, group = fit.predict(key)
                prior = persistence(key, track="retrospective", retrospective=targets)
                if comparison is not None and output == "uv_index":
                    if climate is not None:
                        climate = constrain_uv(climate, key.valid_time)
                    if prior is not None:
                        prior = constrain_uv(prior, key.valid_time)
                if comparison is not None and output == DIRECTION:
                    speed, _ = fit.predict(ForecastKey(hour, "wind_speed_10m", horizon))
                    if speed is None or speed < CALM_WIND_LIMIT:
                        climate, group = None, None
                references[key] = observed
                predictions["climatology"][key] = climate
                predictions["persistence"][key] = prior
                writer.writerow(
                    [
                        key.location,
                        utc_key(hour),
                        horizon,
                        utc_key(key.valid_time),
                        output,
                        observed,
                        climate,
                        group,
                        prior,
                    ]
                )
            horizons[horizon] = evaluate_group(
                output, horizon, references, predictions, scientific=comparison is not None
            )
        summary = scientific_summary if comparison is not None else aggregate_horizons
        outputs[output] = {"horizons": horizons, "aggregate": summary(horizons)}
    return outputs


def _run_validation(path: Path, targets: dict, fit, comparison) -> dict:
    pending = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            pending = Path(handle.name)
            with gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as stream:
                    result = validation_report(targets, fit, stream, comparison=comparison)
        pending.replace(path)
        return result
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def plot_validation(outputs: dict, matrix: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(4, 2, figsize=(11, 9), sharex=True, layout="constrained")
    try:
        for axis, (output, result) in zip(axes.flat, outputs.items(), strict=True):
            metric = "brier" if output == RAIN else "rmse"
            for model, color in zip(MODELS, ("#14786d", "#8d480d"), strict=True):
                series = [
                    row["paired"][model]["scores"][metric] for row in result["horizons"].values()
                ]
                axis.plot(list(result["horizons"]), series, label=model.capitalize(), color=color)
            label = "Brier score" if output == RAIN else f"RMSE ({matrix[output]['target_unit']})"
            axis.set_title(output.replace("_", " "))
            axis.set_ylabel(label)
            axis.set_xticks([1, 6, 12, 18, 24])
            axis.grid(alpha=0.25)
        axes[0, 0].legend()
        figure.supxlabel("Forecast horizon (hours)")
        figure.suptitle("Lahore paired validation on archived proxy targets")
        figure.savefig(path, dpi=150)
    finally:
        plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("artifacts/scientific-v2/baselines")
    )
    parser.add_argument(
        "--archive-cutoff", type=timestamp, help="UTC data cutoff, default acquisition completion"
    )
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES)
    parser.add_argument(
        "--plot", action="store_true", help="write a validation plot with the analysis extra"
    )
    args = parser.parse_args(argv)
    output = args.output_dir
    try:
        if args.plot:
            try:
                import matplotlib  # noqa: F401
            except ImportError as error:
                raise ValueError("install the analysis extra to use --plot") from error
        if any(
            source.resolve().parent == output.resolve() for source in (args.history, args.manifest)
        ):
            raise ValueError("report directory must be separate from the archive inputs")
        snapshot, digest, acquired = load_archive(args.history, args.manifest)
        if acquired is None:
            raise ValueError("archive manifest needs a completed acquisition")
        cutoff = args.archive_cutoff or acquired
        if cutoff > datetime.now(UTC):
            raise ValueError("archive cutoff cannot be in the future")
        development = {
            **snapshot,
            "records": [
                row
                for row in snapshot["records"]
                if timestamp(row["timestamp_utc"]) < PROTOCOL.test.start
            ],
        }
        targets, matrix = proxy_targets(development, acquired, cutoff)
        counts = proxy_counts(targets, splits=PROTOCOL.partitions[:-1])
        fit = fit_climatology(targets, min_samples=args.min_samples, train=PROTOCOL.fit)
        config = {
            "policy_version": POLICY_VERSION,
            "dataset_sha256": digest,
            "track": "retrospective",
            "archive_acquired_by_utc": acquired.isoformat(),
            "archive_cutoff_utc": cutoff.isoformat(),
            "historical_fit_and_score_availability": "unresolved",
            **PROTOCOL.config(),
            "model_config": {
                "climatology": {
                    "min_samples": fit.min_samples,
                    "timezone": "Asia/Karachi",
                    "fallback": ["month_hour", "hour", "training_wide"],
                },
                "persistence": {"lag_from_valid_time_hours": PERSISTENCE_HOURS},
            },
            "evaluation_config": {
                "partition": PROTOCOL.comparison.name,
                "final_test": "sealed",
                "horizons_hours": list(HORIZONS),
                "aggregation": AGGREGATION,
                "paired_cohort": "intersection of eligible targets and all model predictions",
                "rain_threshold_mm": RAIN_EVENT_MM,
                "direction_output": DIRECTION,
            },
        }
        archive = archive_reference(args.manifest, digest, acquired)
        with stage_at(output) as stage:
            scores = _run_validation(
                stage / "validation-predictions.csv.gz", targets, fit, PROTOCOL.comparison
            )
            if args.plot:
                plot_validation(scores, matrix, stage / "validation.png")
            write_snapshot(stage / "climatology.json", {"config": config, **fit.snapshot()})
            write_snapshot(
                stage / "validation.json",
                {
                    "config": config,
                    "eligibility": matrix,
                    "source_provenance": snapshot["source_provenance"],
                    "tracks": TRACKS,
                    "partitions": counts,
                    "validation": scores,
                },
            )
            identity = publish(output, stage, "baselines", archive)
    except (KeyError, OSError, ValueError) as error:
        print(f"AtmosIQ baseline report failed: {error}", file=sys.stderr)
        return 1
    print(f"Published baseline generation {identity} to {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

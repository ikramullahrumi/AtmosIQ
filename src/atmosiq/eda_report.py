"""Render and stage Lahore exploratory data analysis outputs."""

from math import ceil, radians
from pathlib import Path
from tempfile import TemporaryDirectory

from atmosiq.analysis import LAGS
from atmosiq.domain import FIELDS
from atmosiq.ingestion.storage import write_snapshot

LABELS = {
    "temperature_2m": "Temperature",
    "relative_humidity_2m": "Humidity",
    "precipitation": "Total precipitation",
    "rain": "Liquid rain",
    "wind_speed_10m": "Wind speed",
    "wind_direction_10m": "Wind direction",
    "uv_index": "UV index",
    "us_aqi": "US AQI",
    "rain_event": "Rain occurrence",
}



def _figures(report: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(figure, name):
        for suffix in ("png", "svg"):
            figure.savefig(output / f"{name}.{suffix}", dpi=180, facecolor="white")
        plt.close(figure)

    samples = report["samples"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for ax, field in zip(axes.flat, ("temperature_2m", "us_aqi", "uv_index", "rain"), strict=True):
        for label, sample in samples.items():
            hourly = sample["hourly_utc"][field]
            ax.plot(
                [int(hour) for hour in hourly],
                [item["value"] for item in hourly.values()],
                marker=".",
                label=label,
            )
        ax.set(title=LABELS[field], xlabel="UTC hour", ylabel=FIELDS[field][0], xlim=(0, 23))
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Lahore hourly profiles by seasonal sample")
    save(fig, "hourly-profiles")

    fig, (daily, rain, wind) = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for label, sample in samples.items():
        values = sample["daily_utc"]["rain"].values()
        totals = [item["value"] if item["hours"] == 24 else float("nan") for item in values]
        daily.plot(range(1, len(totals) + 1), totals, ".-", label=label)
    daily.set(title="Daily liquid rain", xlabel="Day in window", ylabel="UTC daily sum (mm)")
    daily.legend(fontsize=8)
    rates = [
        sample["rain_events"]["thresholds_mm"][">=0.1"]["percent"] for sample in samples.values()
    ]
    rain.bar(list(samples), [value if value is not None else float("nan") for value in rates])
    rain.set(title="Rain-event prevalence", ylabel="Hours at or above 0.1 mm (%)")
    rain.tick_params(axis="x", rotation=30)
    fig.delaxes(wind)
    wind = fig.add_subplot(133, projection="polar")
    wind.set_theta_zero_location("N")
    wind.set_theta_direction(-1)
    for label, sample in samples.items():
        sectors = sample["wind"]["sectors"]
        percent = [100 * count / max(sum(sectors), 1) for count in sectors]
        wind.plot([radians(i * 45) for i in range(9)], [*percent, percent[0]], ".-", label=label)
    wind.set_title("Non-calm wind bearings (%)")
    save(fig, "rain-and-wind")

    rows = ceil(len(samples) / 2)
    fig, axes = plt.subplots(
        rows, 2, figsize=(10, rows * 3), squeeze=False, sharey=True, layout="constrained"
    )
    for ax, (label, sample) in zip(axes.flat, samples.items(), strict=False):
        for field in ("temperature_2m", "us_aqi", "uv_index", "rain"):
            stats = sample["autocorrelation"][field]
            ax.plot(
                range(len(LAGS)),
                [stats[str(lag)]["pearson_r"] for lag in LAGS],
                ".-",
                label=LABELS[field],
            )
        ax.set(
            title=label,
            xticks=range(len(LAGS)),
            xticklabels=LAGS,
            xlabel="Lag (hours)",
            ylabel="Pearson r",
            ylim=(-1.05, 1.05),
        )
        ax.axhline(0, color="0.5", linewidth=0.8)
    if len(samples) % 2:
        axes.flat[-1].set_visible(False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Autocorrelation at exact UTC lags")
    save(fig, "autocorrelation")

    station = report.get("station")
    if station and station["pairs"]:
        fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
        observed = [pair["station"] for pair in station["matched"]]
        modeled = [pair["cams"] for pair in station["matched"]]
        low, high = min(min(observed), min(modeled)), max(max(observed), max(modeled))
        ax.scatter(observed, modeled, alpha=0.65, s=20)
        ax.plot((low, high), (low, high), "--", color="0.4", label="Equal concentration")
        ax.set(
            title=f"ARC Lahore and CAMS PM2.5 ({station['pairs']} paired hours)",
            xlabel="ARC station (µg/m³)",
            ylabel="CAMS model (µg/m³)",
        )
        ax.legend()
        save(fig, "station-pm25")

    if "history" in report:
        months = report["history"]["months"]
        positions = range(len(months))
        ticks = list(positions)[::3]
        tick_labels = [list(months)[index] for index in ticks]
        fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
        for ax, field, metric in zip(
            axes.flat,
            ("temperature_2m", "us_aqi", "uv_index", "rain"),
            ("median", "median", "maximum", "total"),
            strict=True,
        ):
            ax.plot(
                positions,
                [
                    item["fields"][field].get(metric) if item["complete_calendar_month"] else None
                    for item in months.values()
                ],
                "o-",
                label=metric,
                markersize=3,
            )
            if field in ("temperature_2m", "us_aqi"):
                ax.plot(
                    positions,
                    [
                        item["fields"][field].get("maximum")
                        if item["complete_calendar_month"]
                        else None
                        for item in months.values()
                    ],
                    ".--",
                    label="maximum",
                )
            if field == "us_aqi":
                ax.axhline(500, color="0.5", linestyle=":", label="500")
            ax.set(
                title=LABELS[field], ylabel=FIELDS[field][0], xticks=ticks, xticklabels=tick_labels
            )
            ax.tick_params(axis="x", rotation=25)
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle("Complete Lahore calendar months (Asia/Karachi)")
        save(fig, "monthly-history")

        missing = [
            [
                100
                * (period["expected_hours"] - period["fields"][field]["usable"])
                / period["expected_hours"]
                for period in months.values()
            ]
            for field in FIELDS
        ]
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        heatmap = ax.imshow(missing, aspect="auto", vmin=0, vmax=100, cmap="magma")
        fig.colorbar(heatmap, ax=ax, label="Unavailable or invalid hours (%)")
        ax.set(
            title="Monthly data quality (Asia/Karachi)",
            xticks=ticks,
            xticklabels=tick_labels,
            yticks=range(len(FIELDS)),
            yticklabels=[LABELS[field] for field in FIELDS],
        )
        ax.tick_params(axis="x", rotation=25)
        if not any(any(row) for row in missing):
            ax.text(
                0.5,
                0.5,
                "100% of in-scope hours usable",
                transform=ax.transAxes,
                color="white",
                ha="center",
                va="center",
            )
        save(fig, "monthly-data-quality")


def _markdown(report: dict) -> str:
    samples = report["samples"]
    lines = [
        "# Lahore full historical audit" if "history" in report else "# Lahore seasonal audit",
        "",
        "## Coverage",
        "",
        "| Sample | UTC dates | Expected | Complete | Missing source hours | Duplicates |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, sample in samples.items():
        window = sample["window"]
        count = sample["coverage"]
        missing = sum(len(source["missing_hours_utc"]) for source in count["sources"].values())
        duplicates = sum(source["duplicate_rows"] for source in count["sources"].values())
        lines.append(
            f"| {label} | {window['start_date']} to {window['end_date_inclusive']} | "
            f"{sample['expected_hours']} | {sample['complete_hours']} | "
            f"{missing} | {duplicates} |"
        )
    lines += [
        "",
        "## Seasonal summaries",
        "",
        "| Sample | Temperature median °C | AQI median | UV maximum | Rain ≥0.1 mm | Wind mean |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, sample in samples.items():
        fields = sample["fields"]
        rain = sample["rain_events"]["thresholds_mm"][">=0.1"]
        lines.append(
            f"| {label} | {_show(fields['temperature_2m'].get('median'))} | "
            f"{_show(fields['us_aqi'].get('median'))} | "
            f"{_show(fields['uv_index'].get('maximum'))} | "
            f"{rain['events']}/{sample['rain_events']['hours']} | "
            f"{_show(sample['wind']['mean_degrees'])}° |"
        )
    station = report.get("station")
    if station:
        lines += [
            "",
            "## Station comparison",
            "",
            f"Matched {station['pairs']} UTC hourly PM2.5 concentrations. "
            f"CAMS minus station bias was {_show(station['mean_bias'])} µg/m³ and "
            f"MAE was {_show(station['mae'])} µg/m³. Pearson r was "
            f"{_show(station['pearson_r'])}. The station comparison covers one sensor.",
        ]
    estimate = report.get("acquisition")
    if estimate:
        lines += [
            "",
            "## Acquisition estimate",
            "",
            f"{estimate['hours']:,} expected hours and {estimate['planned_requests']} "
            f"base requests. Estimated storage is {estimate['estimated_checkpoint_bytes']:,} "
            f"checkpoint bytes plus {estimate['estimated_snapshot_bytes']:,} snapshot bytes. "
            f"Estimated elapsed time is {estimate['estimated_seconds']} seconds before retries.",
        ]
    if report.get("probes"):
        lines += [
            "",
            "## Provider probes",
            "",
            "| Endpoint sample | UTC range | Valid timestamps | Availability fields |",
            "|---|---|---:|---|",
        ]
        for probe in report["probes"]:
            times = f"{probe['first']} to {probe['last']}" if "first" in probe else "Unavailable"
            count = probe.get("nonnull", {}).get("time", 0)
            timing = ", ".join(probe.get("timing_keys", [])) or "None returned"
            lines.append(f"| {probe['name']} | {times} | {count} | {timing} |")
    if "history" in report:
        details = report["history"]
        data = report["manifest"]
        full = samples["full period"]
        lines += [
            "",
            "## Historical dataset",
            "",
            f"{data['dataset_rows']:,} rows, {data['dataset_bytes']:,} bytes, "
            f"{data['request_attempts']} request attempts, and {data['elapsed_seconds']:.2f} "
            "seconds of logged acquisition time.",
            "",
            f"SHA-256 `{data['dataset_sha256']}`.",
            "",
            "| Field | Usable hours | Missing | Invalid | Longest gap (hours) |",
            "|---|---:|---:|---:|---:|",
        ]
        for field, values in full["fields"].items():
            gap = details["longest_field_gaps"][field]["hours"]
            lines.append(
                f"| {LABELS[field]} | {values['usable']:,} | {values['missing']:,} | "
                f"{len(values['invalid']):,} | {gap:,} |"
            )
        lines += [
            "",
            "## Lahore seasonal periods",
            "",
            "| Season | Hours | Median °C | Median US AQI | Liquid rain (mm) | Wet hours |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for label, period in details["seasons"].items():
            values = period["fields"]
            rain = period["rain_events"]["thresholds_mm"][">=0.1"]["events"]
            lines.append(
                f"| {label} | {period['expected_hours']:,} | "
                f"{_show(values['temperature_2m'].get('median'))} | "
                f"{_show(values['us_aqi'].get('median'))} | "
                f"{_show(values['rain']['total'])} | {rain} |"
            )
        extremes = details["aqi_above_500"]
        lines += [
            "",
            "## Modeled AQI above 500",
            "",
            f"{extremes['hours']} hours across {len(extremes['episodes'])} episodes. "
            "The dataset preserves the original AQI values. The JSON report lists all "
            "episodes and any matching component evidence.",
        ]
        if "component_checks" in extremes:
            checks = extremes["component_checks"]
            verified = sum(check["verified_component_maximum"] for check in checks)
            lines.append(
                f"The targeted request verified the same-grid pollutant maximum in "
                f"{verified} of {len(checks)} checked hours."
            )
    lines += [
        "",
        "## Timing and findings",
        "",
        f"{report['eligibility']['with_availability_timestamp']} of "
        f"{report['eligibility']['source_windows']} source windows record an availability "
        "timestamp. Environmental fields remain unverified for issue-time use.",
        "",
        "The JSON report includes per-field distributions, quality flags, consecutive "
        "constant runs, rain-threshold sensitivity, correlations and paired counts, "
        "daily and hourly summaries, and the field eligibility matrix.",
        "",
    ]
    return "\n".join(lines)


def _show(value) -> str:
    return f"{value:.2f}" if value is not None else "—"


def publish_report(report: dict, output: Path, *, plots: bool) -> None:
    """Render all requested outputs before replacing individual report files."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        stage = Path(directory)
        write_snapshot(stage / "report.json", report)
        if "manifest" in report:
            write_snapshot(stage / "manifest.json", report["manifest"])
        (stage / "report.md").write_text(_markdown(report), encoding="utf-8")
        if plots:
            _figures(report, stage)
        output.mkdir(exist_ok=True)
        for file in sorted(stage.iterdir()):
            file.replace(output / file.name)

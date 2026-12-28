"""AtmosIQ dashboard entry point."""

import os
from datetime import UTC, datetime, timedelta

import streamlit as st

from atmosiq.dashboard_data import (
    LABELS,
    SnapshotReader,
    cache_lifetime,
    demo_snapshot,
    read_bounded,
)
from atmosiq.dashboard_research import LIMIT, load_research
from atmosiq.publication import UNITS, forecast_method
from atmosiq.time import LOCAL_TIME, timestamp

MINT = "#76D5B9"
AMBER = "#F1BF76"
BLUE = "#8DBBF5"
MUTED = "#A7B9CB"
GRID = "#283848"
COLORS = (MINT, BLUE, AMBER, "#BAA6E8", "#E9969F")
MODEL_NAMES = {
    "sarimax": "SARIMAX",
    "lstm": "LSTM",
    "random_forest": "Random Forest",
    "climatology": "Climatology",
    "persistence": "Persistence",
    "portfolio": "Portfolio",
}

st.set_page_config(page_title="AtmosIQ | Lahore intelligence", layout="wide")


def css():
    st.markdown(
        """
    <style>
      [data-testid="stAppViewContainer"] {background:#101721;}
      [data-testid="stMainBlockContainer"] {max-width:1320px; padding-top:2.0rem;}
      [data-testid="stSidebar"] {border-right:1px solid #2c3d4d;}
      [data-testid="stMetric"] {padding: .9rem 1rem; border-radius:10px;
          border:1px solid #314454; background:#192431;}
      [data-testid="stMetricLabel"] {color:#bacbdd;}
      [data-testid="stMetricValue"] {font-variant-numeric:tabular-nums;}
      h1,h2,h3 {letter-spacing:-.025em;}
      @media (max-width: 760px) {
        [data-testid="stMainBlockContainer"] {padding:1.5rem 1rem 3rem;}
        [data-testid="stMetric"] {min-width:0;}
        [data-testid="stMetricValue"] {font-size:1.25rem;}
      }
    </style>
    """,
        unsafe_allow_html=True,
    )


def label(name):
    return LABELS.get(name, MODEL_NAMES.get(name, name.replace("_", " ").capitalize()))


def local(value, *, brief=False, seconds=False):
    if seconds:
        fmt = "%d %b %Y, %H:%M:%S PKT"
    else:
        fmt = "%H:%M" if brief else "%d %b %Y, %H:%M PKT"
    return (
        (value if isinstance(value, datetime) else timestamp(value))
        .astimezone(LOCAL_TIME)
        .strftime(fmt)
    )


def shown(output, value):
    if value is None:
        return "Unavailable"
    if output == "rain_probability":
        return f"{value:.0%}"
    suffix = "" if output in ("us_aqi", "uv_index") else f" {UNITS[output]}"
    return f"{value:.1f}".removesuffix(".0") + suffix


def plot(fig, key, alt, *, height=320):
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=24, t=26, b=72),
        autosize=True,
        paper_bgcolor="#192431",
        plot_bgcolor="#192431",
        font_color="#EAF1F8",
        hoverlabel=dict(bgcolor="#253747", font_color="#F0F4F8"),
        xaxis=dict(gridcolor=GRID, automargin=True),
        yaxis=dict(gridcolor=GRID, automargin=True),
        legend=dict(orientation="h", y=-0.27),
    )
    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        theme=None,
        alt=alt,
        config={"displaylogo": False, "responsive": True},
    )


@st.cache_data(max_entries=3, show_spinner=False)
def cached_research(path, modification):
    return load_research(read_bounded(path, LIMIT))


@st.cache_resource(max_entries=4, show_spinner=False)
def snapshot_reader(source, lifetime):
    return SnapshotReader(source, lifetime)


def snapshot():
    if mode == "Demonstration":
        return demo_snapshot()
    empty = {"issue": None, "forecasts": [], "current": [], "activity": []}
    if not live_source:
        st.warning("Source unavailable. No live publication endpoint is configured.")
        return empty
    reading = snapshot_reader(live_source, cache_lifetime()).read(refresh=refresh_live)
    if reading.error:
        reason = {
            "deadline": "Retrieval deadline exceeded.",
            "unreachable": "Source unavailable.",
            "invalid": "Snapshot validation failed.",
        }[reading.error]
        st.warning(f"The live publication could not be loaded. {reason}")
    if reading.incomplete_count is not None:
        if reading.incomplete_issue:
            st.warning(
                f"Incomplete issue at {local(reading.incomplete_issue)}. "
                f"{reading.incomplete_count} of 192 forecast values are available."
            )
        else:
            st.warning("The latest publication has no forecast issue.")
    if reading.cached:
        displayed = local(reading.retrieved_at, seconds=True)
        st.info(f"Showing a cached publication retrieved {displayed}.")
    elif reading.content:
        st.caption(f"Displayed publication retrieved {local(reading.retrieved_at, seconds=True)}")
    attempted = local(reading.attempted_at, seconds=True)
    successful = (
        local(reading.last_success_at, seconds=True) if reading.last_success_at else "Unavailable"
    )
    health = "Failed" if reading.error else "Reachable"
    st.caption(f"Connection {health} · Last attempt {attempted} · Last success {successful}")
    return reading.content or empty


def notice(content):
    if mode == "Demonstration":
        st.info("Demonstration mode · Conditions, forecasts and agent events are synthetic.")
    elif content.get("generated_at"):
        age = datetime.now(UTC) - timestamp(content["generated_at"])
        st.caption(f"Published {local(content['generated_at'])} · time shown in Lahore")
        if age.total_seconds() < -300:
            st.warning("The publication timestamp is in the future. Verify the source clock.")
        elif age.total_seconds() > 7200:
            st.warning(
                "This publication is stale. Check the forecast valid times and acquisition cutoff."
            )
    issue = content["issue"]
    if issue:
        available = sum(row["value"] is not None for row in content["forecasts"])
        if issue["state"] != "completed":
            if available:
                st.warning(f"Incomplete issue. {available} of 192 forecast values are available.")
            else:
                st.warning("Incomplete issue. No forecast values are available.")
        elif issue["health"] != "healthy":
            st.warning(
                f"{issue['health'].capitalize()} issue · provider fallbacks or unavailable "
                "values are identified in the forecast details."
            )
        st.caption(f"{available} of 192 forecast values available")
        if (
            mode != "Demonstration"
            and (datetime.now(UTC) - timestamp(issue["cutoff"])).total_seconds() > 7200
        ):
            st.warning("The forecast acquisition cutoff is more than two hours old.")


def events(content, kind):
    return [event for event in content["activity"] if event["kind"] == kind]


def active_alerts(content):
    latest = {}
    for event in sorted(
        events(content, "alert"), key=lambda row: (row["issue"], row["recorded_at"])
    ):
        latest[event["record"].get("alert_id", event["event_id"])] = event
    return [event for event in latest.values() if event["record"].get("transition") != "resolved"]


def line_forecast(rows, output, key):
    if not rows:
        st.info("No forecast rows are available for this output.")
        return
    if all(row["value"] is None for row in rows):
        st.info("All forecast values for this output are unavailable or undefined.")
        return
    import plotly.graph_objects as go

    by_hour = {row["horizon"]: row for row in rows}
    origin = timestamp(rows[0]["valid_time"]) - timedelta(hours=rows[0]["horizon"])
    x = [
        (origin + timedelta(hours=h)).astimezone(LOCAL_TIME).replace(tzinfo=None)
        for h in range(1, 25)
    ]
    fig = go.Figure()
    if output == "wind_direction_10m":
        for fallback, name, color in [
            (False, "Routed forecast", MINT),
            (True, "Provider fallback", AMBER),
        ]:
            bearings = [
                row
                for row in rows
                if row["value"] is not None and (row["status"] == "fallback") == fallback
            ]
            if not bearings:
                continue
            fig.add_trace(
                go.Scatterpolar(
                    r=[row["horizon"] for row in bearings],
                    theta=[row["value"] for row in bearings],
                    mode="markers",
                    name=name,
                    marker=dict(color=color, size=9),
                    text=[local(row["valid_time"]) for row in bearings],
                    hovertemplate="%{text}<br>Bearing %{theta:.0f}°<extra>%{fullData.name}</extra>",
                )
            )
        fig.update_layout(
            polar=dict(
                bgcolor="#192431",
                angularaxis=dict(
                    direction="clockwise",
                    rotation=90,
                    tickvals=[0, 90, 180, 270],
                    ticktext=["N", "E", "S", "W"],
                ),
                radialaxis=dict(range=[0, 24], tickvals=[6, 12, 18, 24]),
            )
        )
        st.caption("Clockwise bearing from north. Distance from the center is forecast lead time.")
    else:
        for status, color, name in (
            ("ok", MINT, "Routed forecast"),
            ("fallback", AMBER, "Provider fallback"),
        ):
            selected = [by_hour.get(h, {}) for h in range(1, 25)]
            y = [row.get("value") if row.get("status") == status else None for row in selected]
            if all(value is None for value in y):
                continue
            fig.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    connectgaps=False,
                    name=name,
                    line=dict(
                        color=color, dash="dot" if status == "fallback" else "solid", width=3
                    ),
                    marker=dict(size=5, symbol="diamond" if status == "fallback" else "circle"),
                    customdata=[row.get("model", "") for row in selected],
                    hovertemplate=(
                        "%{x|%d %b %H:%M} PKT<br>%{y:.2f}<br>%{customdata}<extra></extra>"
                    ),
                )
            )
        fig.update_xaxes(title="Valid time · PKT", tickformat="%H:%M")
        fig.update_yaxes(
            title=UNITS[output], tickformat=".0%" if output == "rain_probability" else None
        )
    fig.update_layout(showlegend=True)
    plot(
        fig,
        key,
        f"Twenty-four-hour {label(output)} forecast with source categories and missing gaps.",
    )


def overview():
    st.title("Lahore overview")
    st.caption(datetime.now(LOCAL_TIME).strftime("Lahore, Pakistan  ·  %A, %d %B  ·  %H:%M PKT"))
    content = snapshot()
    notice(content)
    current = {row["output"]: row for row in content["current"]}
    st.header("Current conditions")
    for target, output in zip(
        st.columns(4) if current else (None,) * 4,
        ("temperature_2m", "us_aqi", "relative_humidity_2m", "wind_speed_10m"),
        strict=True,
    ):
        if target is None:
            continue
        row = current.get(output)
        target.metric(label(output), shown(output, row["value"]) if row else "—", border=True)
        if row:
            source_type = row["record_type"].replace("_", " ")
            target.caption(
                f"{row['source']} · {source_type} · {local(row['valid_time'], brief=True)} PKT"
            )
            if (datetime.now(UTC) - timestamp(row["acquired_at"])).total_seconds() > 7200:
                target.caption("Stale capture")
        else:
            target.caption("Unavailable")
    if not current:
        st.info("Current provider conditions are unavailable.")
    main, status = st.columns([3, 2])
    with main:
        st.header("Next 24 hours")
        line_forecast(
            [r for r in content["forecasts"] if r["output"] == "us_aqi"], "us_aqi", "overview-aqi"
        )
    with status:
        st.header("Issue status")
        issue = content["issue"]
        if issue:
            st.markdown(f"**{issue['health'].capitalize()} · {issue['state']}**")
            st.write(f"Issue {local(issue['issue_time'])}")
            st.caption(f"Acquisition cutoff {local(issue['cutoff'])}")
            st.caption(f"Portfolio {issue['portfolio_version']}")
        else:
            st.info("No forecast issue is available.")
        st.subheader("Active advisories")
        alerts = active_alerts(content)
        for item in alerts[:4]:
            record = item["record"]
            st.write(record["title"])
            st.caption(f"Severity {record.get('severity', 'unavailable')} · {local(item['issue'])}")
        if not alerts:
            st.caption("No active advisories in the available records.")
        agents = [
            item["record"]
            for item in events(content, "agent")
            if item["record"].get("agent") != "workflow"
        ]
        if agents:
            st.caption(
                "Agent results: "
                + ", ".join(
                    f"{label(r.get('agent', 'agent'))} "
                    f"{r.get('status', 'unavailable').replace('_', ' ')}"
                    for r in agents[-4:]
                )
            )


def forecasts():
    import pandas as pd

    st.title("Forecast intelligence")
    content = snapshot()
    notice(content)
    if not content["issue"]:
        st.info("Forecasts will appear after an issue is published.")
        return
    st.caption(f"Issue {local(content['issue']['issue_time'])} · all leads +1 to +24")
    output = st.selectbox("Forecast output", list(LABELS), format_func=label)
    rows = sorted(
        (row for row in content["forecasts"] if row["output"] == output),
        key=lambda row: row["horizon"],
    )
    st.header(label(output))
    line_forecast(rows, output, "forecast-chart")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Lead (h)": row["horizon"],
                    "Valid time (PKT)": local(row["valid_time"]),
                    "Forecast": shown(output, row["value"]),
                    "Status": row["status"],
                    "Source or model": row["model"],
                    "Method": label(
                        row.get("method") or forecast_method(row["model"], content["mode"])
                    ),
                    "Version": row["model_version"],
                    "Provenance": "; ".join(row.get("provenance", [])),
                    "Fallback reason": row.get("fallback_reason"),
                }
                for row in rows
            ]
        ),
        hide_index=True,
        width="stretch",
    )


def alerts_reports():
    import pandas as pd

    st.title("Alerts and reports")
    content = snapshot()
    notice(content)
    alerts, reports = st.tabs(["Hazard advisories", "Weather reports"])
    with alerts:
        selected = st.radio("Advisory history", ["Active", "All transitions"], horizontal=True)
        listed = active_alerts(content) if selected == "Active" else events(content, "alert")
        if not listed:
            st.info("No advisories in this view.")
        for item in reversed(listed):
            event = item["record"]
            with st.expander(
                f"{event['title']} · severity {event.get('severity', '—')} · "
                f"{event.get('transition', '')}",
                expanded=len(listed) == 1,
            ):
                st.write(f"{label(event.get('category', 'hazard'))} · {local(item['issue'])}")
                source = event.get("threshold_source", "")
                if source.startswith(("https://www.airnow.gov/", "https://www.who.int/")):
                    st.write("Published guidance", source)
                elif source:
                    st.write("Project advisory threshold", source)
                else:
                    st.write("Threshold source unavailable.")
                st.write(
                    "Thresholds",
                    ", ".join(str(v) for v in event.get("thresholds", [])),
                    event.get("unit", ""),
                )
                guidance = event.get("guidance", {})
                if guidance:
                    people = st.tabs(["General public", "Sensitive groups", "Outdoor workers"])
                    for page, group in zip(
                        people,
                        ["general_public", "sensitive_groups", "outdoor_workers"],
                        strict=True,
                    ):
                        page.write(guidance.get(group, "Guidance unavailable."))
                triggers = event.get("triggers", [])
                if triggers:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Valid time (PKT)": local(row["valid_time"]),
                                    "Value": row["value"],
                                    "Source": row["model"],
                                    "Severity": row.get("severity", event.get("severity")),
                                }
                                for row in triggers
                            ]
                        ),
                        hide_index=True,
                    )
                if event.get("limitations"):
                    st.caption(" · ".join(event["limitations"]))
    with reports:
        records = events(content, "report")
        if not records:
            st.info("No reports have been published.")
        for item in reversed(records):
            report = item["record"]
            with st.expander(
                f"{report['title']} · {local(item['issue'])}", expanded=len(records) == 1
            ):
                st.text(report.get("text", "Report unavailable."))
                st.caption(
                    f"{label(report.get('trigger', 'report'))} · "
                    f"Forecast {report.get('forecast_ref', 'unavailable')}"
                )
                if report.get("alert_refs"):
                    st.caption("Alerts: " + ", ".join(report["alert_refs"]))


def history(evidence):
    import pandas as pd
    import plotly.graph_objects as go

    data = evidence["history"]
    st.caption(
        f"{sum(data['counts'].values()):,} archived hourly rows · modeled/reanalysis sources"
    )
    output = st.selectbox("Historical variable", list(LABELS), format_func=label)
    source_field = "rain_event" if output == "rain_probability" else output
    st.caption(f"Historical source: {data['sources'].get(source_field, 'unavailable')}")
    if output == "rain_probability":
        st.caption("Historical event frequency uses liquid rain ≥0.1 mm in the preceding hour.")
    metric = "Event frequency" if output == "rain_probability" else UNITS[output]
    left, right = st.columns(2)
    monthly = data["monthly"].get(output, [])
    with left:
        st.subheader("Monthly profile")
        plot(
            go.Figure(
                go.Scatter(
                    x=[r["period"] for r in monthly],
                    y=[r["value"] for r in monthly],
                    mode="markers" if output == "wind_direction_10m" else "lines+markers",
                    line_color=MINT,
                )
            ).update_yaxes(title=metric),
            "history-month",
            "Monthly historical profile.",
        )
    with right:
        st.subheader("Hourly profile")
        hourly = data["hourly"].get(output, {})
        plot(
            go.Figure(go.Bar(x=list(hourly), y=list(hourly.values()), marker_color=BLUE))
            .update_yaxes(title=metric)
            .update_xaxes(title="Hour in Lahore"),
            "history-hour",
            "Mean by local hour.",
        )
    with st.expander("Seasonality, distributions and data quality"):
        season = data["seasonal"].get(output, {})
        st.caption("Calendar seasons use DJF, MAM, JJA and SON.")
        st.dataframe(
            pd.DataFrame([{"Season": key, "Value": value} for key, value in season.items()]),
            hide_index=True,
        )
        values = data["values"].get(output, [])
        plot(
            go.Figure(go.Histogram(x=values, marker_color=MINT, nbinsx=30)),
            "history-distribution",
            "Historical value distribution.",
        )
        st.dataframe(pd.DataFrame(monthly), hide_index=True)
        st.caption("Missing direction includes calm hours. Direction profiles use circular means.")
    with st.expander("Extremes and weather–AQI relationships"):
        st.caption(
            "Highest archived values in the selected series, subject to source and proxy limits."
        )
        st.dataframe(
            pd.DataFrame(data["extremes"].get(output, []), columns=["Value", "Valid time"]),
            hide_index=True,
        )
        points = data["weather_aqi_pairs"]
        plot(
            go.Figure(
                go.Scattergl(
                    x=[a for a, _, _ in points],
                    y=[b for _, b, _ in points],
                    mode="markers",
                    marker=dict(color=BLUE, size=4, opacity=0.5),
                )
            )
            .update_xaxes(title="Temperature (°C)")
            .update_yaxes(title="Modeled US AQI"),
            "history-relation",
            "Sampled temperature and modeled AQI pairs. Association does not imply causation.",
        )


def evaluation(evidence):
    import pandas as pd
    import plotly.graph_objects as go

    track = st.radio(
        "Evidence cohort", ["Retrospective comparison", "Held-out retrospective"], horizontal=True
    )
    data = evidence["heldout" if track.startswith("Held") else "comparison"]
    output = st.selectbox("Evaluated output", list(LABELS), format_func=label)
    item = data[output]
    horizons = item["horizons"]
    model_names = list(horizons["24"]["paired"])
    scores = {score for row in horizons["24"]["paired"].values() for score in row["scores"]}
    metric = st.selectbox(
        "Score", sorted(scores), index=sorted(scores).index("rmse"), format_func=str.upper
    )
    st.caption(
        "Common forecast keys · scores are per output and horizon · retrospective modeled targets"
    )
    fig = go.Figure()
    for i, model in enumerate(model_names):
        y = [horizons[str(h)]["paired"][model]["scores"].get(metric) for h in range(1, 25)]
        fig.add_trace(
            go.Scatter(
                x=list(range(1, 25)),
                y=y,
                name=label(model),
                mode="lines+markers",
                connectgaps=False,
                line_color=COLORS[i % len(COLORS)],
            )
        )
    plot(
        fig.update_xaxes(title="Hours ahead").update_yaxes(title=metric.upper()),
        "evaluation-horizons",
        "Paired retrospective score by forecast horizon.",
    )
    st.subheader("+24 hours")
    st.dataframe(
        pd.DataFrame(
            [
                {"Model": label(name), "Paired keys": row["count"], **row["scores"]}
                for name, row in horizons["24"]["paired"].items()
            ]
        ),
        hide_index=True,
    )
    st.subheader("All-horizon summary")
    st.json(item["aggregate"]["paired"], expanded=False)
    if output == "rain_probability":
        st.subheader("Rain probability reliability at +24")
        reliability = go.Figure(
            go.Scatter(
                x=[0, 1], y=[0, 1], name="Perfect calibration", line=dict(color=MUTED, dash="dot")
            )
        )
        for i, (name, bins) in enumerate(horizons["24"].get("paired_reliability", {}).items()):
            reliability.add_trace(
                go.Scatter(
                    x=[b["mean_probability"] for b in bins],
                    y=[b["event_rate"] for b in bins],
                    name=label(name),
                    mode="lines+markers",
                    marker_color=COLORS[i % len(COLORS)],
                    customdata=[b["count"] for b in bins],
                    hovertemplate="Forecast %{x:.2f}<br>Event rate %{y:.2f}<br>n=%{customdata}",
                )
            )
        plot(
            reliability.update_xaxes(title="Mean forecast probability").update_yaxes(
                title="Observed event rate"
            ),
            "reliability",
            "Rain reliability for common keys at 24 hours.",
        )
    if output == "precipitation":
        st.subheader("Wet and dry performance at +24")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": label(name),
                        "Cohort": subset,
                        "Keys": score["count"],
                        **score["scores"],
                    }
                    for name, cohorts in horizons["24"].get("paired_precipitation", {}).items()
                    for subset, score in cohorts.items()
                ]
            ),
            hide_index=True,
        )
    if output == "wind_direction_10m":
        st.caption("Wind errors wrap around 0° and exclude undefined calm direction.")
    decision = evidence["decisions"][output]
    recommended = decision["recommendation"]
    st.subheader("Selection rationale")
    status = decision["status"].replace("_", " ")
    st.write(f"Retrospective recommendation: {label(recommended)} · {status}")
    st.json(decision.get("candidates", {}), expanded=False)


def shap(evidence):
    import plotly.graph_objects as go

    st.caption(
        f"Verified TreeSHAP · Random Forest {evidence['forest_generation'][:12]} · "
        f"{evidence['explanation_track']}"
    )
    output = st.selectbox("Explained output", list(evidence["shap"]), format_func=label)
    component = evidence["shap"][output]
    st.write(f"Attribution scale: {component['scale']}")
    st.caption(
        "Attribution describes contributions within the fitted model. It does not show causation."
    )
    left, right = st.columns(2)
    with left:
        st.subheader("Across verified samples")
        top = sorted(component["global"].items(), key=lambda item: item[1])[-9:]
        plot(
            go.Figure(
                go.Bar(
                    x=[v for _, v in top],
                    y=[label(k) for k, _ in top],
                    orientation="h",
                    marker_color=MINT,
                )
            ),
            "shap-global",
            "Mean absolute contribution across verified samples.",
        )
    with right:
        st.subheader("One verified prediction")
        samples = component["samples"]
        selected = st.selectbox(
            "Issue and lead",
            range(len(samples)),
            format_func=lambda i: f"{local(samples[i]['origin'])} · +{samples[i]['horizon']} h",
        )
        row = samples[selected]
        st.caption(f"Reference {component['base']:.4g} · prediction {row['prediction']:.4g}")
        top = sorted(row["contribution"].items(), key=lambda item: abs(item[1]))[-9:]
        plot(
            go.Figure(
                go.Bar(
                    x=[v for _, v in top],
                    y=[label(k) for k, _ in top],
                    orientation="h",
                    marker_color=[MINT if v >= 0 else AMBER for _, v in top],
                )
            ),
            "shap-local",
            "Signed local TreeSHAP contributions.",
        )
    st.info(
        "LSTM attribution is unavailable. The recorded verification withheld those explanations."
    )


def research():
    st.title("Historical analysis and model evaluation")
    from pathlib import Path

    path = os.getenv("ATMOSIQ_RESEARCH", "")
    try:
        evidence = cached_research(path, Path(path).stat().st_mtime_ns) if path else None
    except (OSError, ValueError, KeyError, TypeError):
        st.warning("The verified research export could not be loaded.")
        return
    if evidence is None:
        st.info("Configure a verified research export to explore historical evidence.")
        return
    historical, metrics, explanations = st.tabs(
        ["Historical analysis", "Model evaluation", "Explainability"]
    )
    with historical:
        history(evidence)
    with metrics:
        evaluation(evidence)
    with explanations:
        shap(evidence)


def monitoring():
    import pandas as pd

    st.title("Agent activity and system monitoring")
    content = snapshot()
    notice(content)
    agent, llm, drift = st.tabs(["Workflow history", "LLM activity", "Drift and requests"])
    with agent:
        st.caption(
            "Activity is for this snapshot. See workflow diagnostics for missed or failed runs."
        )
        rows = events(content, "agent")
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Run": item["run_id"],
                            "Issue (PKT)": local(item["issue"]),
                            "Agent": item["record"].get("agent"),
                            "Status": item["record"].get("status"),
                            "Acquisition": item["record"].get("acquisition"),
                            "Duration (ms)": item["record"].get("duration_ms"),
                            "Forecast keys": item["record"].get("actual_keys"),
                            "Forecast health": item["record"].get("health"),
                        }
                        for item in rows
                    ]
                ),
                hide_index=True,
            )
        else:
            st.info("No workflow executions in the available records.")
    with llm:
        rows = events(content, "llm_call")
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Recorded (PKT)": local(item["recorded_at"]),
                            "Agent": item["record"].get("agent"),
                            "Status": item["record"].get("status"),
                            "Failure": item["record"].get("failure"),
                            "Latency (ms)": item["record"].get("latency_ms"),
                            "Attempt": item["record"].get("attempt"),
                        }
                        for item in rows
                    ]
                ),
                hide_index=True,
            )
            if any(item["record"].get("status") == "failed" for item in rows):
                st.caption("Failed wording attempts can fall back to deterministic text.")
        else:
            st.info("No LLM call records are available.")
    with drift:
        rows = events(content, "drift")
        if rows:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Metric": label(item["record"].get("metric", "")),
                            "Type": item["record"].get("type"),
                            "Status": item["record"].get("status"),
                            "Score": item["record"].get("score"),
                            "Threshold": item["record"].get("threshold"),
                            "Sample count": item["record"].get("sample_count"),
                            "Reference": item["record"].get("reference"),
                        }
                        for item in rows
                    ]
                ),
                hide_index=True,
            )
        else:
            st.info("No compatible drift results are available.")
        requests = events(content, "retraining")
        if requests:
            st.subheader("Retraining requests")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Request": item["event_id"],
                            "Issue (PKT)": local(item["issue"]),
                            "Status": item["record"].get("status"),
                        }
                        for item in requests
                    ]
                ),
                hide_index=True,
            )
        else:
            st.caption("No retraining requests are recorded.")


css()
st.sidebar.title("AtmosIQ")
st.sidebar.caption("Lahore · Weather & air quality")
mode = st.sidebar.radio(
    "Data mode",
    ("Live", "Demonstration"),
    index=1 if st.query_params.get("data") == "demo" else 0,
    key="mode",
)
live_source = os.getenv("ATMOSIQ_SNAPSHOT", "")
refresh_live = mode == "Live" and st.sidebar.button("Refresh live data", disabled=not live_source)
navigation = st.navigation(
    [
        st.Page(overview, title="Overview", default=True),
        st.Page(forecasts, title="Forecast intelligence"),
        st.Page(alerts_reports, title="Alerts & reports"),
        st.Page(research, title="Historical analysis"),
        st.Page(monitoring, title="Agent activity"),
    ]
)
navigation.run()

"""Deterministic Lahore forecast advisories and episode transitions."""

from dataclasses import dataclass
from math import isfinite

from atmosiq.forecast import time_key, unit
from atmosiq.model_selection import document_hash
from atmosiq.targets import HORIZONS, OUTPUTS

AIRNOW = "https://www.airnow.gov/aqi/aqi-basics/"
WHO_UV = (
    "https://www.who.int/news-room/questions-and-answers/item/radiation-the-ultraviolet-(uv)-index"
)
PROJECT = "docs/agents.md#alert-thresholds"
AUDIENCES = ("general_public", "sensitive_groups", "outdoor_workers")
GUIDANCE = {
    "air_quality": (
        "Check local air quality before prolonged outdoor activity.",
        "Consider reducing prolonged outdoor exertion and follow your care plan.",
        "Check local air quality and discuss lower-exposure tasks or breaks with your supervisor.",
    ),
    "temperature": (
        "Plan outings for a more moderate part of the day.",
        "Consider shorter outings and access to a temperature-controlled space.",
        "Review shift timing, protective clothing and break arrangements.",
    ),
    "precipitation": (
        "Allow extra travel time and check local weather notices.",
        "Plan a sheltered route and allow extra time.",
        "Review rain protection, visibility and footing before outdoor work.",
    ),
    "humidity": (
        "Plan strenuous activities around the warmer and more humid hours.",
        "Check temperature as well as humidity when planning an outing.",
        "Review heat conditions and access to breaks before strenuous work.",
    ),
    "uv": (
        "Use shade and sun protection during the indicated hours.",
        "Plan shaded activity and follow your individual sun-protection guidance.",
        "Arrange shaded breaks and use protective clothing where practical.",
    ),
    "wind": (
        "Use care around loose outdoor items and exposed routes.",
        "Consider a sheltered route during the indicated hours.",
        "Check equipment wind limits and secure loose materials before work.",
    ),
}


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    output: str
    levels: tuple[float, ...]
    source: str = PROJECT
    lower: bool = False

    def __post_init__(self):
        if (
            self.category not in GUIDANCE
            or self.output not in OUTPUTS
            or not self.name
            or not self.source
            or not 1 <= len(self.levels) <= 3
            or any(not isfinite(value) for value in self.levels)
            or tuple(sorted(set(self.levels), reverse=self.lower)) != self.levels
        ):
            raise ValueError("invalid alert threshold rule")


RULES = (
    Rule("us_aqi", "air_quality", "us_aqi", (101, 151, 201), AIRNOW),
    Rule("hot", "temperature", "temperature_2m", (38, 42)),
    Rule("cold", "temperature", "temperature_2m", (5, 0), lower=True),
    Rule("rain_amount", "precipitation", "precipitation", (5, 15)),
    Rule("rain_probability", "precipitation", "rain_probability", (0.7, 0.9)),
    Rule("humidity", "humidity", "relative_humidity_2m", (85, 95)),
    Rule("uv", "uv", "uv_index", (3, 8), WHO_UV),
    Rule("wind", "wind", "wind_speed_10m", (35, 55)),
)


def assess(rows, rule, *, stale=False, as_of=None):
    by_key = {(row["output"], row["horizon"]): row for row in rows}
    cutoff = time_key(as_of) if as_of is not None else None
    available = [
        row
        for row in rows
        if row["output"] == rule.output
        and row["value"] is not None
        and (cutoff is None or row["valid_time"] > cutoff)
    ]
    provider = any(row["status"] == "fallback" for row in available)
    crossings = []
    for row in available if not stale else ():
        value = row["value"]
        severity = sum(value <= limit if rule.lower else value >= limit for limit in rule.levels)
        if not severity:
            continue
        bearing = (
            by_key.get(("wind_direction_10m", row["horizon"])) if rule.category == "wind" else None
        )
        crossings.append(
            {
                "value": value,
                "valid_time": row["valid_time"],
                "horizon": row["horizon"],
                "model": row["model"],
                "model_version": row["model_version"],
                "status": row["status"],
                "provenance": row["provenance"],
                "severity": severity,
                "direction": bearing,
            }
        )
    count = 0 if stale else len(available)
    if crossings:
        status = "triggered"
    else:
        status = "clear" if count == len(HORIZONS) else "insufficient_evidence"
    return {
        "rule": rule.name,
        "category": rule.category,
        "output": rule.output,
        "status": status,
        "thresholds": list(rule.levels),
        "threshold_source": rule.source,
        "unit": unit(rule.output),
        "severity": max((row["severity"] for row in crossings), default=0),
        "available": count,
        "triggers": sorted(crossings, key=lambda row: row["horizon"]),
        "limitations": [
            note
            for flag, note in (
                (stale, "stale_issue"),
                (count < len(HORIZONS), "partial_coverage"),
                (provider, "provider_forecast"),
                (
                    rule.output == "rain_probability" and provider,
                    "provider_probability_event_definition",
                ),
                (rule.source == PROJECT, "project_advisory"),
            )
            if flag
        ],
    }


def transition(current, previous, location, issue_time, policy):
    """Return a new episode change only for an actionable transition."""
    active = previous is not None and previous["transition"] != "resolved"
    if current["status"] == "insufficient_evidence":
        return None
    if current["status"] == "clear":
        if not active:
            return None
        action = "resolved"
    elif not active:
        action = "opened"
    elif current["severity"] > previous["severity"]:
        action = "escalated"
    else:
        return None
    identity = (
        previous["alert_id"]
        if active
        else document_hash([location, current["rule"], policy, issue_time])
    )
    return {
        **current,
        "alert_id": identity,
        "transition": action,
        "threshold_version": policy,
        "guidance": dict(zip(AUDIENCES, GUIDANCE[current["category"]], strict=True))
        if action != "resolved"
        else {},
    }

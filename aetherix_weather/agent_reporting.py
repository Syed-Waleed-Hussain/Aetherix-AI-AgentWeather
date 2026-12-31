"""Threshold alerts and a news-style report grounded entirely in graph state."""

from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
import json
import math
import os
import re
from time import perf_counter, sleep

import pandas as pd
import requests

DEFAULT_THRESHOLDS = {
    "us_aqi": {"elevated": 101, "high": 151},
    "temperature_c": {"elevated": 38, "high": 42},
    "precipitation_mm": {"elevated": 7.5, "high": 15},
    "wind_speed_kmh": {"elevated": 40, "high": 60},
    "uv_index": {"elevated": 6, "high": 8},
    "relative_humidity_percent": {"elevated": 90, "high": 97},
    "rain_occurred": {"elevated": 0.85, "high": 0.95},
    "wind_direction_degrees": {"elevated": 90, "high": 135},
}
AUDIENCES = ("general", "outdoor_workers", "sensitive_groups")
ALERT_TYPES = {
    "us_aqi": "high_aqi", "temperature_c": "extreme_heat",
    "precipitation_mm": "heavy_rain", "wind_speed_kmh": "strong_wind", "uv_index": "high_uv",
    "relative_humidity_percent": "high_humidity", "rain_occurred": "rain_likely",
    "wind_direction_degrees": "wind_shift",
}
LABELS = {
    "temperature_c": "Temperature", "relative_humidity_percent": "Humidity",
    "wind_speed_kmh": "Wind speed", "wind_direction_degrees": "Wind direction",
    "precipitation_mm": "Hourly precipitation", "rain_occurred": "Rain probability",
    "uv_index": "UV index", "us_aqi": "Air quality",
}
PRECAUTIONS = {
    "high_aqi": (
        "Reduce prolonged strenuous outdoor activity.",
        "Move strenuous tasks indoors where practical and plan indoor breaks.",
        "Choose lighter outdoor activities or spend more time indoors.",
    ),
    "extreme_heat": (
        "Drink water and spend time in shade or a cooler place.",
        "Schedule strenuous tasks for cooler hours and take water and shade breaks.",
        "Avoid long sessions in direct sun and take cooling breaks.",
    ),
    "heavy_rain": (
        "Use another route if you encounter a flooded road.",
        "Pause work in exposed or flood-prone locations.",
        "Stay away from floodwater, storm drains, and fast-flowing water.",
    ),
    "strong_wind": (
        "Stay clear of trees, loose objects, and power lines.",
        "Secure loose materials and review outdoor work conditions before continuing.",
        "Move activities away from trees and unsecured structures.",
    ),
    "high_uv": (
        "Seek shade and use protective clothing and sunscreen.",
        "Use shade during breaks and wear protective clothing.",
        "Plan shaded activities and use sun protection.",
    ),
    "high_humidity": (
        "Reduce exertion if conditions become uncomfortable and take breaks in a cooler place.",
        "Schedule breaks and monitor workers for heat stress when conditions are hot.",
        "Consider lighter activity or an indoor break if the humidity is uncomfortable.",
    ),
    "rain_likely": (
        "Plan for possible rain and check current conditions before travel.",
        "Keep rain protection available and reassess exposed tasks as conditions change.",
        "Plan a sheltered route or indoor option.",
    ),
    "wind_shift": (
        "Use caution near loose objects and exposed locations.",
        "Reassess wind exposure and secure materials before continuing outdoor work.",
        "Choose sheltered routes and avoid exposed locations during strong winds.",
    ),
}
ALERT_LABELS = {
    "high_aqi": "air quality", "extreme_heat": "heat", "heavy_rain": "rainfall",
    "strong_wind": "wind", "high_uv": "UV",
    "high_humidity": "humidity", "rain_likely": "rain probability", "wind_shift": "wind shift",
}


def validated_thresholds(overrides: dict) -> dict:
    thresholds = {metric: levels.copy() for metric, levels in DEFAULT_THRESHOLDS.items()}
    for metric, levels in overrides.items():
        if metric not in thresholds or not isinstance(levels, dict) or set(levels) != {"elevated", "high"}:
            raise ValueError("Each override requires a supported alert metric and both severity levels.")
        if not all(type(value) in (int, float) and math.isfinite(value) for value in levels.values()):
            raise ValueError("Alert thresholds must be finite numbers.")
        if levels["elevated"] >= levels["high"]:
            raise ValueError("Elevated severity must have a lower threshold than high severity.")
        thresholds[metric] = levels
    return thresholds


def calculate_alerts(predictions: list[dict], thresholds: dict, audience: str) -> list[dict]:
    alerts = []
    audience_index = AUDIENCES.index(audience)
    by_metric = defaultdict(list)
    for row in predictions:
        if row["metric"] in thresholds and math.isfinite(row["value"]):
            by_metric[row["metric"]].append(row)
    directions = {row["horizon"]: row for row in by_metric["wind_direction_degrees"]}
    speeds = {row["horizon"]: row["value"] for row in by_metric["wind_speed_kmh"]}
    by_metric["wind_direction_degrees"] = [
        row | {"value": abs((row["value"] - directions[hour - 1]["value"] + 180) % 360 - 180)}
        for hour, row in directions.items()
        if hour - 1 in directions and speeds.get(hour, 0) >= thresholds.get(
            "wind_speed_kmh", DEFAULT_THRESHOLDS["wind_speed_kmh"]
        )["elevated"]
    ]
    for metric, rows in by_metric.items():
        if not rows or metric not in thresholds:
            continue
        levels = thresholds[metric]
        kind = ALERT_TYPES[metric]
        label = "Hourly wind direction change in strong winds" if kind == "wind_shift" else LABELS[metric]
        for row in sorted(rows, key=lambda item: item["horizon"]):
            value = row["value"]
            if value < levels["elevated"]:
                continue
            severity = "high" if value >= levels["high"] else "elevated"
            start = row["valid_at_utc"]
            end = (pd.Timestamp(start) + pd.Timedelta(1, unit="h")).isoformat()
            if (
                alerts and alerts[-1]["metric"] == metric and alerts[-1]["severity"] == severity
                and alerts[-1]["end_utc_exclusive"] == start
            ):
                alert = alerts[-1]
                alert["end_utc_exclusive"] = end
                alert["peak"] = max(alert["peak"], value)
                if row["model"] not in alert["models"]:
                    alert["models"].append(row["model"])
                continue
            threshold = levels[severity]
            alerts.append({
                "type": kind, "severity": severity, "start_utc": start,
                "end_utc_exclusive": end, "metric": metric, "threshold": threshold,
                "unit": row["unit"], "peak": value, "audience": audience,
                "explanation": f"{label} meets the {threshold:g} {row['unit']} alert threshold.",
                "precaution": PRECAUTIONS[kind][audience_index],
                "precautions": dict(zip(AUDIENCES, PRECAUTIONS[kind])), "models": [row["model"]],
            })
    return sorted(alerts, key=lambda alert: (alert["start_utc"], alert["type"]))


# Used when the configured model has been retired by the provider.
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
AUDIENCE_LABELS = {"general": "General public", "outdoor_workers": "Outdoor workers",
                   "sensitive_groups": "Children and sensitive groups"}
FAILURES = {"groq_configuration_missing", "groq_rate_limited", "groq_http_error", "groq_network_error",
            "groq_invalid_response", "groq_model_unavailable", "groq_ungrounded_response"}
COMPASS = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")
AQI_BANDS = ((50, "good"), (100, "moderate"), (150, "unhealthy for sensitive groups"),
             (200, "unhealthy"), (300, "very unhealthy"))


class ProviderError(Exception):
    """Fixed category for a provider error, safe for the decision log."""

    def __init__(self, category, attempts=()):
        super().__init__(category)
        self.attempts = list(attempts)


class Narrative(str):
    """Provider text together with its per-request call log."""

    attempts: list = []


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def karachi_time(value: str) -> str:
    return pd.Timestamp(value).tz_convert("Asia/Karachi").strftime("%H:%M PKT, %d %b %Y")


def report_facts(state: dict) -> dict:
    """Rounded values the narrative may use. Nothing outside this object may be quoted."""
    grouped = defaultdict(list)
    for row in state["predictions"]:
        grouped[row["metric"]].append(row)
    outlook = {}
    for metric, rows in grouped.items():
        if metric == "wind_direction_degrees":
            first = min(rows, key=lambda row: row["horizon"])["value"]
            outlook["wind_from"] = COMPASS[round(first / 45) % 8]
            continue
        scale = 100 if metric == "rain_occurred" else 1
        low, high = (pick(rows, key=lambda row: row["value"]) for pick in (min, max))
        outlook[metric] = {"low": round(low["value"] * scale, 1), "low_at": karachi_time(low["valid_at_utc"]),
                           "high": round(high["value"] * scale, 1), "high_at": karachi_time(high["valid_at_utc"]),
                           "unit": "%" if metric == "rain_occurred" else rows[0]["unit"]}
    if "us_aqi" in outlook:
        outlook["us_aqi"]["category_at_high"] = aqi_band(outlook["us_aqi"]["high"])
    return {
        "city": state["city"].title(), "issued": karachi_time(state["issue_utc"]),
        "horizon_hours": state["horizon"], "outlook": outlook,
        "alerts": [{"hazard": ALERT_LABELS[row["type"]], "severity": row["severity"],
                    "from": karachi_time(row["start_utc"]), "until": karachi_time(row["end_utc_exclusive"]),
                    "peak": round(row["peak"] * (100 if row["metric"] == "rain_occurred" else 1), 1)}
                   for row in state["alerts"]],
    }


def aqi_band(value: float) -> str:
    return next((name for limit, name in AQI_BANDS if value <= limit), "hazardous")


def news_prompt(facts: dict) -> str:
    # A flat series has no meaningful peak time, so the writer only sees its value.
    outlook = {metric: {key: row[key] for key in row if key not in ("low", "low_at", "high_at")}
               | {"same_all_hours": True}
               if isinstance(row, dict) and row["low"] == row["high"] else row
               for metric, row in facts["outlook"].items()}
    facts = facts | {"outlook": outlook}
    return (
        "You are a weather news writer. Write one short local news report of 70 to 120 words in plain English "
        "prose, using only the forecast facts in the JSON below. Copy numbers and 24-hour PKT times exactly. "
        "Do not add numbers, places, causes, comparisons or advice that are not in the facts. "
        "Mention every listed alert. If the alerts list is empty, say no alert thresholds are reached. "
        "No headings, lists, markdown or links.\nFACTS: " + json.dumps(facts, ensure_ascii=False, sort_keys=True)
    )


def _numbers(text: str) -> list[float]:
    return [float(item) for item in re.findall(r"\d+(?:\.\d+)?", text)]


def grounded(text, facts: dict) -> bool:
    """Accept prose only when each figure and unit can be traced to the supplied facts."""
    if not isinstance(text, str) or not 80 <= len(text) <= 1600 or re.search(r"https?:|www\.|[*#|<>`{}]", text):
        return False

    def allowed(values):
        return {variant for value in values for variant in (value, float(round(value)))}

    if not set(_numbers(text)) <= allowed(_numbers(json.dumps(facts))):
        return False
    outlook = facts["outlook"]
    for unit, metrics in ((r"°\s?C", ("temperature_c",)), ("km/h", ("wind_speed_kmh",)), (r"mm\b", ("precipitation_mm",)),
                          (r"(?:%|percent)", ("relative_humidity_percent", "rain_occurred"))):
        values = allowed(outlook[name][key] for name in metrics if name in outlook for key in ("low", "high"))
        if not {float(item) for item in re.findall(r"(\d+(?:\.\d+)?)\s?" + unit, text)} <= values:
            return False
    return bool(facts["alerts"]) or not re.search(
        r"\b(warnings?|danger\w*|hazardous|severe|emergency|evacuat\w*|storms?|flood\w*)\b", text, re.I)


def groq_news_report(prompt: str) -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    configured = os.environ.get("GROQ_MODEL", "").strip()
    if not key or not configured:
        raise ProviderError("groq_configuration_missing")
    attempts = []

    def call(model):
        started, called, failure, text = perf_counter(), _now(), None, None
        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json={
                    "model": model, "max_completion_tokens": 1200, "temperature": 0.2,
                    "messages": [{"role": "user", "content": prompt}],
                    **({"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {}),
                },
                timeout=(3, 20),
                allow_redirects=False,
            )
            if response.status_code == 429:
                failure = "groq_rate_limited"
            elif response.status_code == 404:
                failure = "groq_model_unavailable"
            elif response.status_code != 200:
                failure = "groq_http_error"
            else:
                text = response.json()["choices"][0]["message"]["content"].strip()
            retry = response.status_code in {502, 503, 504}
        except requests.RequestException as exc:
            failure, retry = "groq_network_error", isinstance(exc, requests.ConnectionError)
        except (ValueError, KeyError, TypeError, IndexError, AttributeError):
            failure, retry = "groq_invalid_response", False
        attempts.append({"called_at_utc": called, "model": model, "status": "failed" if failure else "ok",
                         "failure": failure, "latency_ms": round((perf_counter() - started) * 1000, 2)})
        return text, failure, retry

    text, failure, retry = call(configured)
    if failure == "groq_model_unavailable" and configured != DEFAULT_GROQ_MODEL:
        text, failure, retry = call(DEFAULT_GROQ_MODEL)
    if failure and retry:
        sleep(0.5)
        text, failure, _ = call(attempts[-1]["model"])
    if failure:
        raise ProviderError(failure, attempts)
    result = Narrative(text)
    result.attempts = attempts
    return result


def template_narrative(facts: dict) -> str:
    """Deterministic news copy used without a provider and whenever a provider fails."""
    outlook, alerts, city = facts["outlook"], facts["alerts"], facts["city"]
    sentences = []
    if alerts:
        first = min(alerts, key=lambda row: row["severity"] != "high")
        sentences.append(f"{first['severity'].capitalize()} {first['hazard']} leads the {city} outlook, "
                         f"with the alert window opening at {first['from']}.")
    if row := outlook.get("temperature_c"):
        sentences.append(f"{city} temperatures are projected to range from {row['low']:.1f} °C at {row['low_at']} "
                         f"to {row['high']:.1f} °C at {row['high_at']}.")
    if row := outlook.get("precipitation_mm"):
        chance = outlook.get("rain_occurred")
        odds = f" The highest hourly chance of rain is {chance['high']:.1f} %." if chance else ""
        sentences.append((f"The wettest hour could bring {row['high']:.1f} mm." if row["high"] > 0
                          else "No measurable hourly rain is predicted.") + odds)
    if row := outlook.get("wind_speed_kmh"):
        origin = f", starting from the {outlook['wind_from']}" if "wind_from" in outlook else ""
        sentences.append(f"Winds peak near {row['high']:.1f} km/h{origin}.")
    if row := outlook.get("us_aqi"):
        sentences.append(f"Air quality peaks at a US AQI of {row['high']:.0f}, rated {row['category_at_high']}.")
    if row := outlook.get("uv_index"):
        sentences.append(f"The UV index reaches {row['high']:.1f} at {row['high_at']}.")
    return " ".join(sentences) or f"The {city} outlook covers the available weather and air-quality signals."


def build_report(
    state: dict, provider: Callable[[str], str] | None = None
) -> tuple[dict, str | None]:
    forecasts, alerts = state["predictions"], state["alerts"]
    mode = {"synthetic": "Synthetic demonstration", "current": "Current model outlook",
            "local": "Forecast from a local historical snapshot"}[state["mode"]]
    if state.get("model_provenance", {}).get("mode") == "current_modeled_inputs":
        mode += " using provider-modeled inputs"
    header = f"{state['city'].title()} — {mode}"
    if not forecasts:
        return {"text": f"{header}\nForecast unavailable. Alert coverage is incomplete.",
                "provider": "template", "metrics": [], "alert_count": len(alerts)}, None

    facts = report_facts(state)
    narrative, provider_status, failure, audit = template_narrative(facts), "template", None, {}
    if provider is not None:
        prompt = news_prompt(facts)
        started, attempts = perf_counter(), []
        audit = {"provider": "groq", "called_at_utc": _now(), "prompt": prompt, "response": None}
        try:
            answer = provider(prompt)
            attempts = getattr(answer, "attempts", [])
            text = str(answer or "").translate({0x202F: " ", 0xA0: " ", 0x2011: "-"})
            text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
            if not grounded(text, facts):
                audit["rejected_response"] = text[:2000]
                raise ProviderError("groq_ungrounded_response", attempts)
            narrative, provider_status, audit["response"] = text, "groq_report", text
        except Exception as exc:
            failure = str(exc) if isinstance(exc, ProviderError) and str(exc) in FAILURES else "groq_failure"
            attempts = getattr(exc, "attempts", [])
            provider_status = "template_fallback"
        if failure == "groq_ungrounded_response" and attempts:
            attempts = [*attempts[:-1], attempts[-1] | {"status": "failed", "failure": failure}]
        audit.update(status="failed" if failure else "ok", failure=failure, attempts=attempts,
                     latency_ms=round((perf_counter() - started) * 1000, 2))
        if attempts:
            audit["model"] = attempts[-1]["model"]

    grouped = defaultdict(list)
    for row in forecasts:
        grouped[row["metric"]].append(row)
    metrics, conditions = [], []
    for name, rows in grouped.items():
        low = min(rows, key=lambda row: row["value"])
        high = max(rows, key=lambda row: row["value"])
        if name == "wind_direction_degrees":
            current = rows[0]
            metrics.append({"metric": name, "first": current})
            conditions.append(f"{LABELS[name]} starts at {current['value']:.0f}° at "
                              f"{karachi_time(current['valid_at_utc'])}.")
            continue
        metrics.append({"metric": name, "minimum": low["value"], "maximum": high["value"],
                        "peak_at_utc": high["valid_at_utc"], "unit": high["unit"]})
        span = (f"{low['value'] * 100:.1f}–{high['value'] * 100:.1f} %" if name == "rain_occurred"
                else f"{low['value']:.2f}–{high['value']:.2f} {high['unit']}")
        peak = f" Peak at {karachi_time(high['valid_at_utc'])}." if high["value"] > low["value"] else ""
        conditions.append(f"{LABELS[name]} {span}.{peak}")
    gaps = len(state["coverage_gaps"])
    highlights = [
        f"{item['severity'].title()} {ALERT_LABELS[item['type']]} alert from {karachi_time(item['start_utc'])} "
        f"until {karachi_time(item['end_utc_exclusive'])}. "
        + " ".join(f"{AUDIENCE_LABELS[key]}: {text}" for key, text in item["precautions"].items())
        for item in sorted(alerts, key=lambda item: (item["severity"] != "high", item["start_utc"]))
    ] or ["No alert threshold was reached by the available predictions."]
    if gaps:
        highlights.append(f"{gaps} forecast values are unavailable. Alerts cover available predictions only.")
    issued = f"Issued {facts['issued']} | {state['horizon']} hours"
    return {
        "text": "\n".join([header, issued, narrative, *highlights, *conditions]),
        "metrics": metrics, "alert_count": len(alerts), "provider": provider_status, "llm_audit": audit,
    }, failure

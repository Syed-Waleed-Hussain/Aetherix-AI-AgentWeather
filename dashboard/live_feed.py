"""Validated client for the public forecast feed. Reads plain JSON, never credentials or models."""

from datetime import datetime, timedelta, timezone
import json
from math import isfinite
import os

import requests

from dashboard.data import METRICS, current_status, local_time

FEED_URL = ("https://raw.githubusercontent.com/Syed-Waleed-Hussain/"
            "Aetherix-AI-AgentWeather/live-data/latest.json")
MAX_BYTES = 2_000_000
LABELS = {"pm2_5_ug_m3": "PM2.5"}
SOURCE_NAMES = {"openweather": "OpenWeather", "open_meteo_modeled": "Open-Meteo model estimate"}


def valid_feed(feed, now=None) -> bool:
    """Require one complete, correctly timed current forecast from the past."""
    try:
        run, now = feed["run"], now or datetime.now(timezone.utc)
        issue, published, observed = (datetime.fromisoformat(value) for value in (
            run["issue_utc"], feed["published_at_utc"], feed["latest_data_utc"]))
        if (feed["schema_version"] != 1 or run["mode"] != "current" or issue.minute or issue.second
                or not observed <= published <= now + timedelta(minutes=5)
                or not issue <= published <= issue + timedelta(hours=2)):
            return False
        grid = set()
        for row in run["predictions"]:
            if (type(row["value"]) not in (int, float) or not isfinite(row["value"])
                    or datetime.fromisoformat(row["valid_at_utc"]) != issue + timedelta(hours=row["horizon"])):
                return False
            grid.add((row["metric"], row["horizon"]))
        return (len(run["predictions"]) == 192
                and grid == {(metric, hour) for metric in METRICS for hour in range(1, 25)}
                and isinstance(feed["history"], list) and isinstance(run["model_provenance"]["sources"], dict))
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


def load_feed(get=requests.get) -> dict:
    url = os.environ.get("AETHERIX_FEED_URL") or FEED_URL
    if not url.startswith(("https://", "http://127.0.0.1:")):
        return {}
    try:
        response = get(url, timeout=(3, 6), allow_redirects=False)
        if response.status_code != 200 or len(response.content) > MAX_BYTES:
            return {}
        feed = json.loads(response.content)
    except (requests.RequestException, ValueError):
        return {}
    return feed if valid_feed(feed) else {}


def data_facts(state: dict, feed: dict | None = None) -> dict[str, str]:
    """Six provenance facts shown beside every forecast."""
    provenance = state.get("model_provenance", {})
    sources = provenance.get("sources", {})
    lineage = provenance.get("field_lineage", {})
    modeled = sorted(key for key, value in sources.items() if "modeled" in value or "reanalysis" in value)
    if state.get("mode") == "current" and state.get("issue_utc"):
        status = current_status(state)
        fresh = {"stale_current": "Stale, over 2 hours old",
                 "archived_current": "Expired, over 24 hours old"}.get(status, "Fresh, under 2 hours old")
        kind = ("Live pipeline forecast" if feed else "Local pipeline forecast")
        if status == "archived_current":
            kind = "Archived pipeline forecast"
    else:
        fresh = "Expired, fixed archive"
        kind = "Synthetic demonstration" if state.get("mode") == "synthetic" else "Historical demonstration"
    stamps = [row["source_timestamp"] for row in lineage.values() if row.get("source_timestamp")]
    latest = max(stamps, key=datetime.fromisoformat) if stamps else state.get("issue_utc")
    return {
        "Forecast generated": local_time(state.get("completed_at_utc")),
        "Latest input data": local_time(latest),
        "Input sources": ", ".join(sorted({SOURCE_NAMES.get(value, value.replace("_", " ")) for value in sources.values()})) or "Unavailable",
        "Freshness": fresh,
        "Modeled inputs": ", ".join(LABELS.get(key) or METRICS.get(key, (key.replace("_", " "),))[0] for key in modeled) or "None",
        "Data mode": kind,
    }

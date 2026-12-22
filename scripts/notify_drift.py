"""Send counts only to an explicitly approved Slack incoming webhook."""

import os
from pathlib import Path
from urllib.parse import urlsplit

import requests

from dashboard.data import read_object


def notify(state, url, authorized=False):
    drift = state.get("drift", {})
    features = len(drift.get("affected_features", []))
    models = len(drift.get("affected_models", []))
    if not (features or models) or state.get("mode") != "current":
        return
    summary = f"Aetherix Karachi drift review requested. Input flags {features}, forecast error flags {models}."
    print(f"::warning::{summary}")
    if not authorized:
        return
    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc != "hooks.slack.com" or not parsed.path.startswith("/services/"):
        raise ValueError("Invalid team destination.")
    response = requests.post(url, json={"text": summary}, timeout=(3, 5), allow_redirects=False)
    if response.status_code != 200 or response.text.strip() != "ok":
        raise RuntimeError("Team notification was not acknowledged.")


if __name__ == "__main__":
    try:
        latest = read_object(Path("outputs/pipeline/last-hourly.json"))
        notify(latest["state"], os.getenv("AETHERIX_TEAM_WEBHOOK", ""), os.getenv("AETHERIX_NOTIFY") == "1")
    except Exception:
        raise SystemExit("Drift notification failed.") from None

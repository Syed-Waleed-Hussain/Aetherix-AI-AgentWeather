"""Free-allowance guard for every Hopsworks write. It fails closed.

Manual mode needs an operator-confirmed budget for the current UTC day.
Automatic mode reads the project's plan and quota live, and applies fixed daily limits.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .storage import write_json_atomic

AUTO_BYTES = 200_000_000
AUTO_JOBS = 200


class DailyLimit(PermissionError):
    """Today's allowance is used. The work can run on another day."""


def live_project():
    """Read the plan and quota record. This makes no changes."""
    from scripts.sync_hopsworks_features import _connect_to_project, _quiet_sdk_call

    project = _connect_to_project()
    from hopsworks_common import client

    def read():
        api = client._get_instance()
        listed = [entry.get("project", entry) for entry in api._send_request("GET", ["project"])]
        plan = next(entry["paymentType"] for entry in listed if entry["id"] == project.id)
        return plan, api._send_request("GET", ["project", project.id])["quotas"]

    return _quiet_sdk_call(read)


def check_free_project(plan, quotas):
    """NOLIMIT is the plan type this project has on the Free tier. Anything else stops."""
    if plan != "NOLIMIT":
        raise PermissionError("The Hopsworks project is no longer on the free plan type.")
    if quotas["yarnUsedQuotaInSecs"] >= 0.9 * quotas["yarnQuotaInSecs"]:
        raise PermissionError("The free compute allowance is almost used.")
    for name in ("hdfsQuota", "featurestoreQuota"):
        if quotas[name] != -1:
            raise PermissionError("The project now has a storage limit. Review it first.")


def reserve(payload_bytes, jobs):
    today = datetime.now(timezone.utc).date().isoformat()
    automatic = os.getenv("AETHERIX_QUOTA_MODE") == "auto"
    if automatic:
        limits = AUTO_BYTES, AUTO_JOBS
    elif os.getenv("AETHERIX_FREE_QUOTA_DATE") == today:
        limits = int(os.getenv("AETHERIX_FREE_BYTES", "0")), int(os.getenv("AETHERIX_FREE_JOBS", "0"))
    else:
        raise PermissionError("Confirm current free storage and compute allowances first.")
    path = Path(os.getenv("AETHERIX_BUDGET_FILE", "outputs/pipeline/free-budget.json"))
    used = json.loads(path.read_text()) if path.exists() else {}
    if used.get("date") != today:
        used = {"date": today, "bytes": 0, "jobs": 0}
    used["bytes"] += 4 * payload_bytes
    used["jobs"] += jobs
    if used["bytes"] > limits[0] or used["jobs"] > limits[1]:
        raise DailyLimit("Insufficient confirmed free allowance.")
    if automatic:
        check_free_project(*live_project())
    write_json_atomic(path, used)

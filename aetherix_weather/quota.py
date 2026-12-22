"""Operator-confirmed free allowances. Fail closed without a current UTC budget."""

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .storage import write_json_atomic


def reserve(payload_bytes, jobs):
    today = datetime.now(timezone.utc).date().isoformat()
    if os.getenv("AETHERIX_FREE_QUOTA_DATE") != today:
        raise PermissionError("Confirm current free storage and compute allowances first.")
    path = Path(os.getenv("AETHERIX_BUDGET_FILE", "outputs/pipeline/free-budget.json"))
    used = json.loads(path.read_text()) if path.exists() else {}
    if used.get("date") != today:
        used = {"date": today, "bytes": 0, "jobs": 0}
    used["bytes"] += 4 * payload_bytes
    used["jobs"] += jobs
    if (used["bytes"] > int(os.getenv("AETHERIX_FREE_BYTES", "0"))
            or used["jobs"] > int(os.getenv("AETHERIX_FREE_JOBS", "0"))):
        raise PermissionError("Insufficient confirmed free allowance.")
    write_json_atomic(path, used)

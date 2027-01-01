"""Hopsworks v1 offline event groups and read-only resource inventory."""

import hashlib
import json
from time import sleep
from .quota import reserve

import pandas as pd

from aetherix_weather.hopsworks_features import FEATURE_GROUP_NAME
from scripts.sync_hopsworks_features import _connect_to_project, _quiet_sdk_call

GROUPS = {
    key: f"aetherix_{key}" for key in
    ("raw_observations", "processed_features", "forecast_ledger", "agent_log", "llm_log", "drift_log")
}
COLUMNS = {"event_id": "string", "event_timestamp": "timestamp", "record_json": "string"}
REGISTRY_NAMES = ("aetherix_temperature_lstm", "aetherix_weather_refresh")


def event(event_id, timestamp, payload):
    return {"event_id": event_id, "event_timestamp": timestamp,
            "record_json": json.dumps(payload, sort_keys=True, allow_nan=False)}


def export_records(raw, features, state):
    # Loaded here so the Hopsworks environment does not need the modeling packages.
    from .agent_drift import drift_events

    request_id, issue = state["request_id"], state["issue_utc"] or state["started_at_utc"]
    groups = {name: [] for name in GROUPS}
    for kind, row in raw:
        identity = "|".join((kind, row["source"], row["source_timestamp"]))
        if row.get("station_id") is not None:
            identity += f'|{row["station_id"]}'
        groups["raw_observations"].append(event(identity, row["timestamp_utc"], row | {"kind": kind}))
    for row in features:
        stamp = row["timestamp_utc"]
        identity = hashlib.sha256(json.dumps(row, sort_keys=True, allow_nan=False).encode()).hexdigest()
        groups["processed_features"].append(event(identity, stamp, row))
    for row in state["predictions"] if state["mode"] != "synthetic" else ():
        identity = f'{request_id}|{row["metric"]}|{row["horizon"]}'
        groups["forecast_ledger"].append(event(identity, issue, row | {
            "request_id": request_id, "issue_utc": issue, "issued_at_utc": state["decisions"][0]["finished_at_utc"],
            "mode": state["mode"], "sources": state["model_provenance"].get("sources", {}),
            "feature_event_id": groups["processed_features"][-1]["event_id"] if features else None,
        }))
    for row in state["decisions"]:
        groups["agent_log"].append(event(f'{request_id}|{row["agent"]}', row["finished_at_utc"], row | {
            "request_id": request_id,
            "errors": [entry["reason"] for entry in state["errors"] if entry["agent"] == row["agent"]],
        }))
    if state.get("llm_audit"):
        audit = state["llm_audit"]
        attempts = audit.get("attempts") or [audit]
        shared = {key: value for key, value in audit.items() if key not in ("attempts", "rejected_response")}
        for number, attempt in enumerate(attempts, 1):
            identity = request_id if len(attempts) == 1 else f"{request_id}|{number}"
            groups["llm_log"].append(event(identity, attempt.get("called_at_utc", issue), shared | attempt | {
                "request_id": request_id, "attempt": number,
                "response": audit.get("response") if attempt.get("status") == "ok" else None,
            }))
    if state.get("drift"):
        groups["drift_log"].append(event(request_id, issue, state["drift"] | {
            "request_id": request_id, "drift_type": "summary"}))
        for row in drift_events(state["drift"]):
            identity = f'{request_id}|{row["drift_type"]}|{row["metric"]}|{row.get("horizon", 0)}'
            groups["drift_log"].append(event(identity, issue, row | {"request_id": request_id}))
    return groups


def reviewed_pilot(path):
    """Only the reviewed local snapshot can supply the one-row pilot."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "c357f1110cf2b5cda9e60722ae685a6e7896e80ddf6ec813147f16eb561d1597":
        raise ValueError("Pilot payload changed. Review required.")
    groups = json.loads(raw)
    rows = groups["forecast_ledger"]
    if (set(groups) != set(GROUPS) or len(rows) != 192 or len({r["event_id"] for r in rows}) != 192
            or any(set(r) != set(COLUMNS) for r in rows) or b"aqicn" in raw.lower()):
        raise ValueError("Invalid pilot schema or source.")
    row, = [r for r in rows if r["event_id"].endswith("|temperature_c|1")]
    return {"forecast_ledger": [row]}


def persist(groups, *, authorized=False, allow_aqicn_storage=False, read_counts=None):
    if not authorized:
        raise PermissionError("Hopsworks writes require both execution and confirmation flags.")
    if not allow_aqicn_storage and any('"aqicn"' in item["record_json"]
                                      for records in groups.values() for item in records):
        raise PermissionError("Confirm AQICN data storage rights before syncing station-derived records.")
    project = _connect_to_project()
    fs = _quiet_sdk_call(project.get_feature_store)
    for kind, rows in groups.items():
        if not rows:
            continue
        frame = pd.DataFrame(rows).drop_duplicates()
        if not frame["event_id"].is_unique:
            raise ValueError("Conflicting event IDs.")
        frame["event_timestamp"] = pd.to_datetime(frame["event_timestamp"], utc=True, format="mixed")
        retry(lambda: store_events(fs, kind, frame, read_counts))


def merge_batches(batches):
    """Combine waiting runs into one write per table. A later copy of an event replaces an earlier one."""
    merged = {name: {} for name in GROUPS}
    for batch in batches:
        for name, rows in batch.items():
            merged[name].update((row["event_id"], row) for row in rows)
    return {name: list(rows.values()) for name, rows in merged.items()}


def retry(action, delays=(0, 20, 60)):
    """Repeat after a network error or a failed remote job. Guard and data errors stop at once."""
    for attempt, delay in enumerate(delays, 1):
        sleep(delay)
        try:
            return action()
        except (PermissionError, ValueError):
            raise
        except Exception as exc:
            if attempt == len(delays):
                raise
            print(f"Attempt {attempt} failed ({type(exc).__name__}). Trying again.", flush=True)


def store_events(fs, kind, frame, read_counts=None):
    """Add the events the table does not hold yet, then read all of them back.

    Stored events are never rewritten. Hopsworks' Hudi version fails on every update of an existing
    row, and the rejected rows then block all later writes to that table.
    """
    from hsfs.feature import Feature

    name = GROUPS[kind]

    def stored(group):
        found = _quiet_sdk_call(lambda: group.filter(
            (group["event_timestamp"] >= frame["event_timestamp"].min().floor("s").to_pydatetime())
            & (group["event_timestamp"] <= frame["event_timestamp"].max().ceil("s").to_pydatetime())
        ).read(dataframe_type="pandas"))
        if read_counts is not None:
            read_counts[kind] = 0 if found.empty else int(found["event_id"].isin(frame["event_id"]).sum())
        return found

    existing = [g for g in _quiet_sdk_call(lambda: fs.get_feature_groups(name)) or [] if g.version == 1]
    missing = frame
    if existing:
        try:
            found = stored(existing[0])
        except Exception:
            if _quiet_sdk_call(lambda: existing[0].commit_details(limit=1)):
                raise
            found = pd.DataFrame(columns=list(COLUMNS))  # Created but never filled.
        differs = not_stored(frame, found)
        missing = differs.loc[~differs["event_id"].isin(found["event_id"])]
        if len(differs) > len(missing):
            print(f"{name}: kept the stored version of {len(differs) - len(missing)} events.", flush=True)
            frame = frame.drop(differs.index.difference(missing.index))
        if missing.empty:
            return
    reserve(len(missing.to_json(orient="records", date_format="iso").encode()), 1)
    group = _quiet_sdk_call(lambda: fs.get_or_create_feature_group(
        name=name, version=1, primary_key=["event_id"], event_time="event_timestamp",
        online_enabled=False, time_travel_format="HUDI", stream=True, statistics_config=False,
        features=[Feature(name=key, type=value) for key, value in COLUMNS.items()],
    ))
    if (list(group.primary_key) != ["event_id"] or group.event_time != "event_timestamp"
            or group.online_enabled is not False or group.time_travel_format != "HUDI"
            or group.stream is not True or getattr(group, "sink_enabled", False)
            or getattr(group, "transformation_functions", ())
            or {f.name: f.type for f in group.features} != COLUMNS):
        raise ValueError("Incompatible event group.")
    _quiet_sdk_call(lambda: group.insert(
        missing, overwrite=False, operation="upsert", storage="offline",
        write_options={"start_offline_materialization": True, "wait_for_job": True,
                       "wait_for_online_ingestion": False},
    ))
    for delay in (0, 2, 5):
        sleep(delay)
        if verified(frame, stored(group)):
            return
    raise ValueError(f"Offline read-back verification failed for {name}.")


def not_stored(expected, actual):
    """Return the expected events that are absent or different in the table."""
    if actual.empty:
        return expected
    if not actual["event_id"].is_unique:
        raise ValueError("Duplicate event IDs in the Feature Store.")
    indexed = actual.set_index("event_id").reindex(expected["event_id"])
    stamps = pd.to_datetime(indexed["event_timestamp"], utc=True, format="mixed").dt.floor("ms")
    same = ((indexed["record_json"].to_numpy() == expected["record_json"].to_numpy())
            & (stamps.to_numpy() == expected["event_timestamp"].dt.floor("ms").to_numpy()))
    return expected.loc[~same]


def verified(expected, actual):
    return bool(not actual.empty and actual["event_id"].is_unique and not_stored(expected, actual).empty)


def read_events(fs, kind, since=None):
    group = _quiet_sdk_call(lambda: fs.get_feature_group(GROUPS[kind], version=1))
    query = group if since is None else group.filter(group["event_timestamp"] >= since)
    frame = _quiet_sdk_call(lambda: query.read(dataframe_type="pandas"))
    return [(row.event_id, json.loads(row.record_json)) for row in frame.itertuples(index=False)]


def inventory(project):
    fs = _quiet_sdk_call(project.get_feature_store)
    result = {"feature_groups": {}, "registry_versions": {}, "remaining_free_plan_quota": None}
    for name in (FEATURE_GROUP_NAME, *GROUPS.values()):
        try:
            groups = _quiet_sdk_call(lambda: fs.get_feature_groups(name))
            for group in groups:
                key = f"{name}:v{group.version}"
                result["feature_groups"][key] = {
                    "primary_key": group.primary_key, "event_time": group.event_time,
                    "schema": {item.name: item.type for item in group.features},
                }
                try:
                    frame = _quiet_sdk_call(lambda: group.select([group.primary_key[0]]).read(dataframe_type="pandas"))
                    result["feature_groups"][key]["rows"] = len(frame)
                except Exception as exc:
                    result["feature_groups"][key]["row_count_error"] = type(exc).__name__
            if not groups:
                result["feature_groups"][name] = {"status": "missing"}
        except Exception as exc:
            result["feature_groups"][name] = {"error": type(exc).__name__}
    registry = _quiet_sdk_call(project.get_model_registry)
    for name in REGISTRY_NAMES:
        try:
            result["registry_versions"][name] = [
                model.version for model in _quiet_sdk_call(lambda: registry.get_models(name))
            ]
        except Exception as exc:
            result["registry_versions"][name] = {"error": type(exc).__name__}
    return result

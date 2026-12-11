"""Hopsworks v1 offline event groups and read-only resource inventory."""

import hashlib
import json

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
    request_id, issue = state["request_id"], state["issue_utc"] or state["started_at_utc"]
    groups = {name: [] for name in GROUPS}
    for kind, row in raw:
        identity = "|".join((kind, row["source"], row["source_timestamp"]))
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
        }))
    for row in state["decisions"]:
        groups["agent_log"].append(event(f'{request_id}|{row["agent"]}', row["finished_at_utc"], row | {
            "request_id": request_id,
            "errors": [entry["reason"] for entry in state["errors"] if entry["agent"] == row["agent"]],
        }))
    if state.get("llm_audit"):
        groups["llm_log"].append(event(request_id, issue, state["llm_audit"]))
    if state.get("drift"):
        groups["drift_log"].append(event(request_id, issue, state["drift"]))
    return groups


def persist(groups, *, authorized=False, allow_aqicn_storage=False):
    if not authorized:
        raise PermissionError("Hopsworks writes require both execution and confirmation flags.")
    if not allow_aqicn_storage and any('"aqicn"' in item["record_json"]
                                      for records in groups.values() for item in records):
        raise PermissionError("Confirm AQICN data storage rights before syncing station-derived records.")
    from hsfs.feature import Feature

    project = _connect_to_project()
    fs = _quiet_sdk_call(project.get_feature_store)
    for kind, rows in groups.items():
        if not rows:
            continue
        name = GROUPS[kind]
        frame = pd.DataFrame(rows).drop_duplicates("event_id")
        frame["event_timestamp"] = pd.to_datetime(frame["event_timestamp"], utc=True, format="mixed")
        group = _quiet_sdk_call(lambda: fs.get_or_create_feature_group(
            name=name, version=1, primary_key=["event_id"], event_time="event_timestamp",
            online_enabled=False, time_travel_format="HUDI", stream=True, statistics_config=False,
            features=[Feature(name=key, type=value) for key, value in COLUMNS.items()],
        ))
        _quiet_sdk_call(lambda: group.insert(
            frame, overwrite=False, operation="upsert", storage="offline",
            write_options={"start_offline_materialization": True, "wait_for_job": True,
                           "wait_for_online_ingestion": False},
        ))
        existing = _quiet_sdk_call(lambda: group.filter(
            group.event_timestamp >= frame["event_timestamp"].min().to_pydatetime()
        ).read(dataframe_type="pandas"))
        values = existing.set_index("event_id")["record_json"]
        if not values.index.is_unique or any(values.get(row.event_id) != row.record_json
                                             for row in frame.itertuples(index=False)):
            raise ValueError(f"Offline read-back verification failed for {name}.")


def read_events(fs, kind, since=None):
    group = _quiet_sdk_call(lambda: fs.get_feature_group(GROUPS[kind], version=1))
    query = group if since is None else group.filter(group.event_timestamp >= since)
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

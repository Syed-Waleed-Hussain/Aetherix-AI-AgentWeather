"""Build current inference features from a durable, source-tagged observation journal."""

from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import sqlite3

import pandas as pd
import requests

from .agent_drift import _feature_drift, _forecast_error_checks, drift_result, seasonal_reference
from .agent_forecast import InputError, LocalForecastSource
from .api import OpenMeteoAPIError, hourly_records, request_json
from .config import AIR_QUALITY_API_URL, LATITUDE, LONGITUDE, WEATHER_API_URL
from .current_providers import KARACHI_RADIUS_KM, ProviderUnavailable, aqicn, openweather, station_distance
from .dataset import align_hourly, create_features, handle_missing

WEATHER = {"temperature_2m": "temperature_c", "relative_humidity_2m": "relative_humidity_percent",
           "precipitation": "precipitation_mm", "wind_speed_10m": "wind_speed_kmh",
           "wind_direction_10m": "wind_direction_degrees", "uv_index": "uv_index"}
AIR = {"us_aqi": "us_aqi", "pm2_5": "pm2_5_ug_m3"}
PRIORITY = {"openweather": 1, "aqicn": 1, "open_meteo_modeled": 0}
MODELED_UNITS = {
    "temperature_2m": {"°C"}, "relative_humidity_2m": {"%"},
    "precipitation": {"mm"}, "wind_speed_10m": {"km/h"},
    "wind_direction_10m": {"°"}, "uv_index": {"", "index"},
    "us_aqi": {"USAQI", "US AQI"}, "pm2_5": {"μg/m³", "µg/m³"},
}


def modeled_hours(session, now, url, fields):
    end = now.replace(minute=0, second=0, microsecond=0)
    hours = 72
    start = end - timedelta(hours=hours - 1)
    payload = request_json(session, url, {
        "latitude": LATITUDE, "longitude": LONGITUDE, "timezone": "GMT",
        "start_hour": start.strftime("%Y-%m-%dT%H:%M"), "end_hour": end.strftime("%Y-%m-%dT%H:%M"),
        "hourly": ",".join(fields),
    }, timeout=8)
    hourly = payload.get("hourly")
    units = payload.get("hourly_units", {})
    if not isinstance(hourly, dict) or not isinstance(units, dict) or payload.get("utc_offset_seconds", 0) != 0:
        raise OpenMeteoAPIError("Invalid modeled time or units metadata.")
    # Preserve valid series when a provider omits UV or returns incompatible units.
    usable = {key: target for key, target in fields.items()
              if key in hourly and (key not in units or units[key] in MODELED_UNITS[key])}
    if not usable:
        raise OpenMeteoAPIError("No compatible modeled fields.")
    rows = hourly_records(payload, "Modeled fallback", tuple(usable), timezone_name="GMT",
                          expected_hours=hours)
    if [row["time"] for row in rows] != [start + timedelta(hours=i) for i in range(hours)]:
        raise OpenMeteoAPIError("Modeled fallback returned mismatched UTC hours.")
    return [
        {"timestamp_utc": row["time"].isoformat(), "source_timestamp": row["time"].isoformat(),
         "source": "open_meteo_modeled", "ingested_at_utc": now.isoformat(),
         **{target: row[key] for key, target in usable.items()}}
        for row in rows
    ]


def collect(session, now, allow_modeled=False):
    rows, failures = [], {}
    for kind, provider, url, fields in (
        ("weather", openweather, WEATHER_API_URL, WEATHER),
        ("air", aqicn, AIR_QUALITY_API_URL, AIR),
    ):
        try:
            # The AQI models learned Open-Meteo's scale, so a station reading is kept for comparison only.
            rows.append(("station" if provider is aqicn else kind, provider(session)))
        except ProviderUnavailable as exc:
            failures[kind] = str(exc)
        if allow_modeled:
            try:
                rows.extend((kind, row) for row in modeled_hours(session, now, url, fields))
            except (ValueError, TypeError, RuntimeError, requests.RequestException):
                failures[f"{kind}_modeled"] = "modeled_provider_unavailable"
    return rows, failures


def persist_raw(db_path: Path, rows: list, start: str, end: str) -> list:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path, timeout=5)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS raw_observations (
            kind TEXT, source TEXT, utc_hour TEXT, source_timestamp TEXT, row_json TEXT NOT NULL,
            PRIMARY KEY (kind, source, utc_hour, source_timestamp))""")
        db.executemany("INSERT OR IGNORE INTO raw_observations VALUES (?,?,?,?,?)", [
            (kind, row["source"] + (f'|{row["station_id"]}' if row.get("station_id") is not None else ""),
             row["timestamp_utc"], row["source_timestamp"], json.dumps(row, allow_nan=False))
            for kind, row in rows
        ])
        return [(kind, json.loads(payload)) for kind, payload in db.execute(
            "SELECT kind, row_json FROM raw_observations WHERE utc_hour BETWEEN ? AND ? "
            "ORDER BY utc_hour, source_timestamp", (start, end)
        )]


def persist_features(db_path: Path, row: dict) -> None:
    with closing(sqlite3.connect(db_path, timeout=5)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS processed_features (
            utc_hour TEXT NOT NULL, generated_at TEXT NOT NULL, row_json TEXT NOT NULL,
            PRIMARY KEY(utc_hour, generated_at))""")
        db.execute("INSERT OR IGNORE INTO processed_features VALUES (?,?,?)", (
            row["timestamp_utc"], row["feature_generated_at_utc"], json.dumps(row, allow_nan=False),
        ))


def fuse(rows, start, end, allow_modeled):
    stamps = pd.date_range(start, end, freq="h")
    candidates = {}
    for kind, row in rows:
        # Older journals did not verify location. Never reuse those AQI values.
        if row["source"] == "aqicn" and station_distance(row.get("station_coordinates")) > KARACHI_RADIUS_KM:
            continue
        if row["source"] == "open_meteo_modeled" and not allow_modeled:
            continue
        observed = pd.Timestamp(row["source_timestamp"])
        hour = pd.Timestamp(row["timestamp_utc"])
        if observed.tzinfo is None or observed.floor("h") != hour:
            raise ValueError("Provider observation and UTC bucket disagree.")
        key = (kind, hour)
        candidates.setdefault(key, []).append(row)

    def ordered(kind, columns):
        output = []
        for stamp in stamps:
            group = sorted(candidates.get((kind, stamp), []),
                           key=lambda r: (PRIORITY[r["source"]], pd.Timestamp(r["source_timestamp"])), reverse=True)
            row = {"timestamp_utc": stamp.isoformat(), "field_sources": {}, "field_lineage": {}}
            for column in columns:
                candidate = next((item for item in group if item.get(column) is not None), None)
                if candidate is not None:
                    row[column] = candidate[column]
                    row["field_sources"][column] = candidate["source"]
                    row["field_lineage"][column] = {
                        key: candidate[key] for key in ("source", "source_timestamp", "ingested_at_utc", "station_id")
                        if key in candidate
                    }
            if group:
                row.update({key: group[0][key] for key in ("source", "source_timestamp", "ingested_at_utc")})
                row["source"] = "+".join(sorted(set(row["field_sources"].values())))
            output.append(row)
        return output

    weather = ordered("weather", WEATHER.values())
    air = ordered("air", AIR.values())
    aligned, _ = align_hourly(weather, air)
    for row, weather_row, air_row in zip(aligned, weather, air):
        row["field_sources"] = weather_row["field_sources"] | air_row["field_sources"]
        row["field_lineage"] = weather_row["field_lineage"] | air_row["field_lineage"]
        row["uv_index_source"] = row["field_sources"].get("uv_index")
    return create_features(handle_missing(aligned, max_forward_fill_hours=0)[0])


class CurrentForecastSource(LocalForecastSource):
    def __init__(self, root, records):
        super().__init__(root)
        self.records = records
        self.recent = pd.DataFrame(records)
        self.recent["_timestamp_utc"] = pd.to_datetime(self.recent["timestamp_utc"], utc=True)

    def forecast(self, requested, horizon):
        if requested is not None:
            raise InputError("Current inference uses the collected issue hour.")
        sources = self.records[-1]["field_sources"]
        if not sources:
            raise InputError("No acceptable issue-hour provider values are available.")
        modeled = any("open_meteo_modeled" in row["field_sources"].values() for row in self.records)
        mode = "current_modeled_inputs" if modeled else "current_observed_inputs"
        result = self.forecast_frame(self.recent, len(self.recent) - 1, horizon, mode)
        result["model_provenance"].update(
            sources=sources, field_lineage=self.records[-1]["field_lineage"],
            modeled_fields=sorted({field for row in self.records
                                   for field, source in row["field_sources"].items()
                                   if source == "open_meteo_modeled"}),
            provider_failures=self.records[-1].get("provider_failures", {}),
        )
        return result

    def monitor(self, store):
        current = self.recent.copy()
        train_end = self.metadata["split"]["train_end_index_exclusive"]
        collected = current.loc[self.recent["field_sources"].map(bool)]
        features = _feature_drift(seasonal_reference(self.frame.iloc[:train_end], collected), collected)
        # Modeled estimates and absent provider fields are excluded as observed truth.
        for metric in WEATHER.values():
            is_observed = [row["field_sources"].get(metric) == "openweather" for row in self.records]
            if metric in current:
                current[metric] = current[metric].where(is_observed)
        for metric in AIR.values():
            is_observed = [row["field_sources"].get(metric) == "aqicn" for row in self.records]
            if metric in current:
                current[metric] = current[metric].where(is_observed)
        with closing(sqlite3.connect(store.path, timeout=5)) as db:
            archive = pd.read_sql_query("""
                SELECT metric, horizon AS forecast_horizon_hours, valid_at_utc AS target_time_utc,
                       json_extract(model_json, '$.name') AS selected_model,
                       json_extract(model_json, '$.dataset_sha256') AS model_dataset, value AS prediction
                FROM forecast_ledger WHERE mode = 'current' AND valid_at_utc BETWEEN ? AND ?
                ORDER BY rowid
                """, db, params=(current["timestamp_utc"].iloc[0], current["timestamp_utc"].iloc[-1]))
        archive["target_time_utc"] = pd.to_datetime(archive["target_time_utc"], utc=True)
        archive = archive.drop_duplicates(["metric", "forecast_horizon_hours", "target_time_utc", "model_dataset"])
        original = archive.loc[archive["model_dataset"].eq(self.dataset_hash)]
        errors = _forecast_error_checks(original, current, self.selections)
        for key, active in self.refreshes.items():
            if not active:
                continue
            _, receipt = active
            refreshed = archive.loc[archive["model_dataset"].eq(receipt["training_rows_sha256"])
                                    & archive["target_time_utc"].gt(receipt["last_observed_utc"])]
            errors.extend(_forecast_error_checks(refreshed, current, {key: {
                "selected_model": receipt["model"], "validation_score": receipt["validation_score"],
                "selection_metric": receipt.get("selection_metric", "mae"),
            }}))
        return drift_result(features, errors, current["timestamp_utc"].iloc[-1])

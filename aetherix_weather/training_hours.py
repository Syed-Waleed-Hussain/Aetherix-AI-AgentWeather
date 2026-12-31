"""Hourly history used for daily training: the same Open-Meteo source as the original dataset."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .dataset import align_hourly, create_features, handle_missing
from .historical import HistoricalAirQualityClient, HistoricalWeatherClient, latest_full_historical_day

WEATHER = ("temperature_c", "relative_humidity_percent", "precipitation_mm",
           "wind_speed_kmh", "wind_direction_degrees")
AIR = ("us_aqi", "pm2_5_ug_m3", "uv_index")
SOURCES = ("weather_source", "air_quality_source")
COLUMNS = ("timestamp_utc", *WEATHER, *AIR, *SOURCES)


def validate_hours(hours):
    """Training needs one row for every UTC hour. A gap would shift lags and targets."""
    if list(hours.columns) != list(COLUMNS):
        raise ValueError("Unexpected training-hour columns.")
    stamps = pd.to_datetime(hours["timestamp_utc"], utc=True)
    if stamps.empty or not stamps.diff().iloc[1:].eq(pd.Timedelta(1, unit="h")).all():
        raise ValueError("Training hours must be consecutive.")
    if hours[list(SOURCES)].isna().any().any():
        raise ValueError("Every training hour needs its source.")
    return hours


def baseline_hours(root: Path):
    frame = pd.read_csv(root / "data/processed/features.csv", usecols=list(COLUMNS))
    return validate_hours(frame[list(COLUMNS)])


def append_recent(hours, today: date | None = None, weather=None, air=None):
    """Add the complete days published after the last stored hour."""
    last = pd.Timestamp(hours["timestamp_utc"].iloc[-1])
    start = (last + timedelta(hours=1)).tz_convert("Asia/Karachi").date()
    end = latest_full_historical_day(today)
    if start > end:
        return hours
    rows = (weather or HistoricalWeatherClient()).fetch(start, end).records
    air_rows = (air or HistoricalAirQualityClient()).fetch(start, end).records
    aligned, _ = align_hourly(rows, air_rows)
    fresh = pd.DataFrame(aligned)[list(COLUMNS)]
    fresh = fresh.loc[pd.to_datetime(fresh["timestamp_utc"], utc=True) > last]
    # Keep only complete hours, up to the first one the provider has not filled yet.
    incomplete = fresh[[*WEATHER, *AIR]].isna().any(axis=1).to_numpy()
    if incomplete.any():
        fresh = fresh.iloc[:incomplete.argmax()]
    return validate_hours(pd.concat([hours, fresh], ignore_index=True)) if len(fresh) else hours


def feature_frame(hours):
    """Rebuild the model inputs with the same code that built the original dataset."""
    validate_hours(hours)
    rows = hours.astype(object).where(hours.notna(), None).to_dict("records")
    weather = [{"timestamp_utc": r["timestamp_utc"], "source": r["weather_source"],
                **{c: r[c] for c in WEATHER}} for r in rows]
    air = [{"timestamp_utc": r["timestamp_utc"], "source": r["air_quality_source"],
            **{c: r[c] for c in AIR}} for r in rows]
    aligned, _ = align_hourly(weather, air)
    frame = pd.DataFrame(create_features(handle_missing(aligned, max_forward_fill_hours=0)[0]))
    frame["_timestamp_utc"] = pd.to_datetime(frame["timestamp_utc"], utc=True)
    return frame

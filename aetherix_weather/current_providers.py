"""Current provider adapters. Secret-bearing HTTP errors are reduced to fixed categories."""

from datetime import datetime, timezone
import math
import os
from time import sleep

import requests

from .config import LATITUDE, LONGITUDE


class ProviderUnavailable(RuntimeError):
    pass


def _fetch(session, url, params, provider):
    try:
        for attempt in range(2):
            try:
                response = session.get(url, params=params, timeout=(3, 7), allow_redirects=False)
            except (requests.ConnectionError, requests.ConnectTimeout):
                if attempt:
                    raise
            else:
                if response.status_code not in {502, 503, 504} or attempt:
                    break
            sleep(0.5)
        if response.status_code != 200:
            raise ProviderUnavailable(f"{provider}_http_{response.status_code}")
        data = response.json()
    except requests.RequestException:
        raise ProviderUnavailable(f"{provider}_network_error") from None
    except ValueError:
        raise ProviderUnavailable(f"{provider}_invalid_response") from None
    if not isinstance(data, dict):
        raise ProviderUnavailable(f"{provider}_invalid_response")
    return data


def _value(value, low, high):
    if type(value) in (int, float) and math.isfinite(value) and low <= value <= high:
        return float(value)
    return None


def _observation(seconds, now, source):
    if type(seconds) not in (int, float) or not math.isfinite(seconds):
        raise ProviderUnavailable(f"{source}_invalid_timestamp")
    try:
        stamp = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        raise ProviderUnavailable(f"{source}_invalid_timestamp") from None
    if not 0 <= (now - stamp).total_seconds() <= 7200:
        raise ProviderUnavailable(f"{source}_stale_or_future")
    return {"timestamp_utc": stamp.replace(minute=0, second=0, microsecond=0).isoformat(),
            "source_timestamp": stamp.isoformat(), "source": source, "ingested_at_utc": now.isoformat()}


def openweather(session, now):
    key = os.environ.get("OPENWEATHER_API_KEY")
    if not key:
        raise ProviderUnavailable("openweather_missing_key")
    data = _fetch(session, "https://api.openweathermap.org/data/2.5/weather",
                  {"lat": LATITUDE, "lon": LONGITUDE, "units": "metric", "appid": key}, "openweather")
    row = _observation(data.get("dt"), now, "openweather")
    main, wind, rain = (data.get(name) for name in ("main", "wind", "rain"))
    main = main if isinstance(main, dict) else {}
    wind = wind if isinstance(wind, dict) else {}
    speed = _value(wind.get("speed"), 0, 130)
    return row | {
        "temperature_c": _value(main.get("temp"), -100, 75),
        "relative_humidity_percent": _value(main.get("humidity"), 0, 100),
        "wind_speed_kmh": speed * 3.6 if speed is not None else None,
        "wind_direction_degrees": _value(wind.get("deg"), 0, 360),
        "precipitation_mm": _value(rain.get("1h"), 0, 1000) if isinstance(rain, dict) else None,
    }


def aqicn(session, now):
    key = os.environ.get("AQICN_API_TOKEN")
    if not key:
        raise ProviderUnavailable("aqicn_missing_token")
    # The coordinate feed selects the nearest reporting station and may change station.
    data = _fetch(session, f"https://api.waqi.info/feed/geo:{LATITUDE};{LONGITUDE}/",
                  {"token": key}, "aqicn")
    body = data.get("data")
    if data.get("status") != "ok" or not isinstance(body, dict):
        raise ProviderUnavailable("aqicn_station_unavailable")
    clock = body.get("time")
    try:
        stamp = datetime.fromisoformat(clock["iso"])
        if stamp.tzinfo is None:
            raise ValueError
    except (TypeError, KeyError, ValueError):
        raise ProviderUnavailable("aqicn_invalid_timestamp") from None
    row = _observation(stamp.timestamp(), now, "aqicn")
    raw_aqi = body.get("aqi")
    if isinstance(raw_aqi, str) and raw_aqi.isascii() and raw_aqi.isdigit() and len(raw_aqi) <= 4:
        raw_aqi = int(raw_aqi)
    aqi = _value(raw_aqi, 0, 1000)
    if aqi is None:
        raise ProviderUnavailable("aqicn_invalid_aqi")
    # Individual AQICN pollutant indices are dimensionless, not concentrations.
    station = body.get("idx")
    if type(station) is not int or station <= 0:
        raise ProviderUnavailable("aqicn_invalid_station")
    return row | {"us_aqi": aqi, "station_id": station}

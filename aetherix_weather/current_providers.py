"""Current provider adapters. Secret-bearing HTTP errors are reduced to fixed categories."""

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import os
from time import sleep

import requests

from .config import LATITUDE, LONGITUDE


class ProviderUnavailable(RuntimeError):
    pass


def _fetch(session, url, params, provider, diagnostics=None):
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
        if diagnostics is not None and getattr(response, "headers", None):
            try:
                server = parsedate_to_datetime(response.headers.get("Date", ""))
                if server.tzinfo is not None:
                    diagnostics["http_date_utc"] = server.astimezone(timezone.utc).isoformat()
            except (ValueError, TypeError, OverflowError):
                pass
        if response.status_code != 200:
            raise ProviderUnavailable(f"{provider}_http_{response.status_code}")
        data = response.json()
    except ValueError:
        raise ProviderUnavailable(f"{provider}_invalid_response") from None
    except requests.RequestException:
        raise ProviderUnavailable(f"{provider}_network_error") from None
    if not isinstance(data, dict):
        raise ProviderUnavailable(f"{provider}_invalid_response")
    return data


def _value(value, low, high):
    if type(value) in (int, float) and math.isfinite(value) and low <= value <= high:
        return float(value)
    return None


def _observation(seconds, now, source, diagnostics=None):
    # Live calls sample UTC after the response. Tests and replays inject a fixed clock.
    now = datetime.now(timezone.utc) if now is None else now
    if now.utcoffset() is None:
        raise ProviderUnavailable(f"{source}_invalid_clock")
    now = now.astimezone(timezone.utc)
    if type(seconds) not in (int, float) or not math.isfinite(seconds):
        raise ProviderUnavailable(f"{source}_invalid_timestamp")
    try:
        stamp = datetime.fromtimestamp(seconds, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        raise ProviderUnavailable(f"{source}_invalid_timestamp") from None
    age = (now - stamp).total_seconds()
    if diagnostics is not None:
        diagnostics.update(received_utc=now.isoformat(), observation_utc=stamp.isoformat(),
                           age_seconds=round(age, 3))
        if "http_date_utc" in diagnostics:
            server = datetime.fromisoformat(diagnostics["http_date_utc"])
            diagnostics["local_minus_http_seconds"] = round((now - server).total_seconds(), 3)
    if age < 0:
        raise ProviderUnavailable(f"{source}_future")
    if age > 7200:
        raise ProviderUnavailable(f"{source}_stale")
    return {"timestamp_utc": stamp.replace(minute=0, second=0, microsecond=0).isoformat(),
            "source_timestamp": stamp.isoformat(), "source": source, "ingested_at_utc": now.isoformat()}


def openweather(session, now=None, *, diagnostics=None):
    key = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    if not key:
        raise ProviderUnavailable("openweather_missing_key")
    data = _fetch(session, "https://api.openweathermap.org/data/2.5/weather",
                  {"lat": LATITUDE, "lon": LONGITUDE, "units": "metric", "appid": key}, "openweather", diagnostics)
    # dt is Unix UTC seconds. The city's timezone offset is for display only.
    row = _observation(data.get("dt"), now, "openweather", diagnostics)
    main, wind, rain = (data.get(name) for name in ("main", "wind", "rain"))
    main = main if isinstance(main, dict) else {}
    wind = wind if isinstance(wind, dict) else {}
    speed = _value(wind.get("speed"), 0, 130)
    fields = {
        "temperature_c": _value(main.get("temp"), -100, 75),
        "relative_humidity_percent": _value(main.get("humidity"), 0, 100),
        "wind_speed_kmh": speed * 3.6 if speed is not None else None,
        "wind_direction_degrees": _value(wind.get("deg"), 0, 360),
        "precipitation_mm": _value(rain.get("1h"), 0, 1000) if isinstance(rain, dict) else None,
    }
    if not any(value is not None for value in fields.values()):
        raise ProviderUnavailable("openweather_no_valid_fields")
    return row | fields


# Local project policy, not a provider freshness or city-boundary guarantee.
KARACHI_RADIUS_KM = 35
KARACHI_BOX = "24.4,66.6,25.3,67.5"


def station_distance(geo):
    if (not isinstance(geo, list) or len(geo) != 2 or _value(geo[0], -90, 90) is None
            or _value(geo[1], -180, 180) is None):
        return math.inf
    lat, lon = map(math.radians, geo)
    origin, longitude = map(math.radians, (LATITUDE, LONGITUDE))
    a = (math.sin((lat - origin) / 2) ** 2
         + math.cos(lat) * math.cos(origin) * math.sin((lon - longitude) / 2) ** 2)
    return 12742 * math.asin(math.sqrt(min(1., a)))


def _local_station(city):
    if not isinstance(city, dict) or station_distance(city.get("geo")) > KARACHI_RADIUS_KM:
        return False
    name = city.get("name")
    return isinstance(name, str) and "karachi" in name.casefold()


def aqicn(session, now=None, *, diagnostics=None):
    key = os.environ.get("AQICN_API_TOKEN", "").strip()
    if not key:
        raise ProviderUnavailable("aqicn_missing_token")
    tried = set()

    def feed(path, uid=None):
        info = {}
        try:
            data = _fetch(session, f"https://api.waqi.info/feed/{path}/", {"token": key}, "aqicn", info)
            result = _station_reading(data, now, info, uid)
        except ProviderUnavailable as exc:
            if diagnostics is not None:
                diagnostics.setdefault("rejected", []).append({**info, "error": str(exc)})
            raise
        if diagnostics is not None:
            diagnostics.update(info)
        return result

    try:
        return feed(f"geo:{LATITUDE};{LONGITUDE}")
    except ProviderUnavailable as exc:
        if str(exc).startswith(("aqicn_http_", "aqicn_network_")):
            raise
        reason = str(exc)

    # Community sensors have negative IDs and are listed only on the map.
    for lookup, params in (("search", {"keyword": "Karachi"}),
                           ("map/bounds", {"latlng": KARACHI_BOX, "networks": "all"})):
        found = _fetch(session, f"https://api.waqi.info/{lookup}/", {"token": key} | params, "aqicn")
        entries = found.get("data") if found.get("status") == "ok" else None
        if entries == [] and reason == "aqicn_no_verified_karachi_station":
            reason = "aqicn_station_unavailable"
        candidates = {}
        for entry in entries if isinstance(entries, list) else []:
            city = entry.get("station") if isinstance(entry, dict) else None
            if isinstance(city, dict) and "lat" in entry:
                city = {"name": city.get("name"), "geo": [entry["lat"], entry.get("lon")]}
            uid = entry.get("uid") if _local_station(city) else None
            if type(uid) is int and uid and uid not in tried:
                candidates[uid] = ("pakistan" not in city["name"].casefold(), station_distance(city["geo"]))
        for uid in sorted(candidates, key=candidates.get):
            tried.add(uid)
            try:
                return feed(f"@{uid}" if uid > 0 else f"A{-uid}", uid)
            except ProviderUnavailable as exc:
                reason = str(exc)
                if reason.startswith(("aqicn_http_429", "aqicn_http_401", "aqicn_network_")):
                    raise
    raise ProviderUnavailable(reason)


def _station_reading(data, now, diagnostics, uid):
    body = data.get("data")
    if data.get("status") != "ok" or not isinstance(body, dict):
        raise ProviderUnavailable("aqicn_station_unavailable")
    station = body.get("idx")
    if type(station) is not int or station == 0:
        raise ProviderUnavailable("aqicn_invalid_station")
    diagnostics["station_id"] = station
    city = body.get("city")
    geo = city.get("geo") if isinstance(city, dict) else None
    distance = station_distance(geo)
    if math.isfinite(distance):
        diagnostics.update(station_coordinates=geo, distance_km=round(distance, 2))
    if uid is not None and station != uid:
        raise ProviderUnavailable("aqicn_station_mismatch")
    if not _local_station(city):
        raise ProviderUnavailable("aqicn_no_verified_karachi_station")
    clock = body.get("time")
    try:
        # Older feeds may supply station-local time with a separate UTC offset.
        iso = clock.get("iso") if isinstance(clock, dict) else None
        if not iso:
            local = datetime.fromisoformat(clock["s"])
            offset = clock["tz"]
            if local.tzinfo is not None or len(offset) != 6 or offset[0] not in "+-" or offset[3] != ":":
                raise ValueError
            iso = local.isoformat() + offset
        stamp = datetime.fromisoformat(iso)
        if stamp.tzinfo is None:
            raise ValueError
    except (TypeError, KeyError, ValueError):
        raise ProviderUnavailable("aqicn_invalid_timestamp") from None
    row = _observation(stamp.timestamp(), now, "aqicn", diagnostics)
    raw_aqi = body.get("aqi")
    if isinstance(raw_aqi, str) and raw_aqi.isascii() and raw_aqi.isdigit() and len(raw_aqi) <= 4:
        raw_aqi = int(raw_aqi)
    aqi = _value(raw_aqi, 0, 1000)
    if aqi is None:
        raise ProviderUnavailable("aqicn_invalid_aqi")
    # Individual AQICN pollutant indices are dimensionless, not concentrations.
    return row | {"us_aqi": aqi, "station_id": station, "station_coordinates": geo}


def check_providers():
    """Read-only probe. Only emit normalized times, station metadata and safe errors."""
    import argparse
    import json
    from pathlib import Path
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser()
    parser.add_argument("--aqicn-only", action="store_true")
    args = parser.parse_args()
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
    passed = True
    with requests.Session() as session:
        for provider in ((aqicn,) if args.aqicn_only else (openweather, aqicn)):
            info = {"provider": provider.__name__, "requested_coordinates": [LATITUDE, LONGITUDE]}
            try:
                row = provider(session, diagnostics=info)
                info["status"] = "PASS"
                info["hour_utc"] = row["timestamp_utc"]
            except ProviderUnavailable as exc:
                info.update(status="FAIL", error=str(exc))
                passed = False
            print(json.dumps(info))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(check_providers())

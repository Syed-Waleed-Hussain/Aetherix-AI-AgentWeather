"""Plotly forecast figures with a compatible offline Streamlit renderer."""

from datetime import timedelta, timezone
import json
from math import asin, atan2, cos, degrees, radians, sin

import streamlit as st

from dashboard.data import METRICS


INK, SURFACE, LINE, DATA = "#0b1a2b", "#0f2338", "#24405a", "#58b9cd"
PKT = timezone(timedelta(hours=5))
SKY = ((-14, (29, 49, 84)), (-5, (66, 66, 100)), (0, (138, 90, 82)), (9, (43, 102, 138)), (40, (40, 112, 150)))


def sun_elevation(moment) -> float:
    """Solar elevation over Karachi in degrees. Same formula as frontend/src/sky.ts."""
    days = moment.timestamp() / 86_400 - 10957.5
    anomaly = radians(357.529 + 0.98560028 * days)
    longitude = radians(280.459 + 0.98564736 * days + 1.915 * sin(anomaly) + 0.02 * sin(2 * anomaly))
    tilt, lat = radians(23.439), radians(24.86)
    declination = asin(sin(tilt) * sin(longitude))
    ascension = atan2(cos(tilt) * sin(longitude), cos(longitude))
    hour_angle = radians((18.697374558 + 24.06570982441908 * days) % 24 * 15 + 67.01) - ascension
    return degrees(asin(sin(lat) * sin(declination) + cos(lat) * cos(declination) * cos(hour_angle)))


def sky_color(elevation: float) -> str:
    low, high = next(((a, b) for a, b in zip(SKY, SKY[1:]) if elevation < b[0]), (SKY[-1], SKY[-1]))
    mix = min(1, max(0, (elevation - low[0]) / ((high[0] - low[0]) or 1)))
    return "rgb({},{},{})".format(*(round(a + (b - a) * mix) for a, b in zip(low[1], high[1])))


def sky_spec(frame) -> dict:
    """The forecast temperature as the horizon line under 24 hours of Karachi sky."""
    figure = forecast_spec(frame, "temperature_c")
    low, high = frame["value"].min(), frame["value"].max()
    start, end = frame["valid_at_pkt"].min(), frame["valid_at_pkt"].max()
    top = float(high) + 5
    figure["data"][0].update(mode="lines", line={"color": "#c9f1f5", "width": 2.5})
    figure["data"].append({
        "type": "scatter", "mode": "lines", "x": figure["data"][0]["x"], "y": [top] * len(frame),
        "line": {"width": 0}, "hoverinfo": "skip", "showlegend": False, "fill": "tonexty",
        "fillgradient": {"type": "horizontal", "colorscale": [
            [i / 96, sky_color(sun_elevation((start + (end - start) * i / 96).tz_localize(PKT)))] for i in range(97)]},
    })
    layout = figure["layout"]
    layout["yaxis"].update(range=[float(low) - 4, top], showgrid=False)
    layout["xaxis"]["showgrid"] = False
    layout["showlegend"] = False
    return figure


def forecast_spec(frame, metric: str) -> dict:
    title, unit = METRICS[metric]
    kind = "bar" if metric == "precipitation_mm" else "scatter"
    trace = {
        "type": kind, "x": [value.isoformat() for value in frame["valid_at_pkt"]],
        "y": frame["value"].tolist(), "text": frame["model"].tolist(),
        "marker": {"color": DATA}, "name": title,
        "hovertemplate": "%{x|%d %b %H:%M} PKT<br>%{y:.2f} " + unit + "<br>%{text}<extra></extra>",
    }
    if kind == "scatter":
        trace.update(mode="markers" if metric == "wind_direction_degrees" else "lines",
                     line={"color": DATA, "width": 2.25})
    axis = {"gridcolor": LINE, "zeroline": False}
    yaxis = {**axis, "title": {"text": unit}}
    if metric == "wind_direction_degrees":
        yaxis.update(range=[0, 360], tickvals=[0, 90, 180, 270, 360],
                     ticktext=["N", "E", "S", "W", "N"])
    if metric == "rain_occurred":
        yaxis["range"] = [0, 100]
    return {"data": [trace], "layout": {
        "height": 320, "margin": {"l": 50, "r": 20, "t": 16, "b": 45},
        "paper_bgcolor": INK, "plot_bgcolor": INK, "hovermode": "x unified",
        "hoverlabel": {"bgcolor": SURFACE, "bordercolor": LINE},
        "font": {"color": "#b4c6d2", "family": "Archivo, Segoe UI, sans-serif"},
        "xaxis": {**axis, "type": "date", "tickformat": "%H:%M\n%d %b"},
        "yaxis": yaxis,
    }}


def draw_forecast(frame, metric: str, sky: bool = False) -> None:
    figure = sky_spec(frame) if sky else forecast_spec(frame, metric)
    options = {"displaylogo": False, "responsive": True}
    label = METRICS[metric][0] + " forecast"
    try:
        import plotly
    except ModuleNotFoundError:
        # Streamlit 1.67 bundles Plotly.js. A prebuilt JSON spec only needs its
        # chart message when the optional Python serializer is unavailable.
        from streamlit.elements.lib.layout_utils import LayoutConfig
        from streamlit.proto.PlotlyChart_pb2 import PlotlyChart

        proto = PlotlyChart(id=f"aetherix-{metric}", spec=json.dumps(figure),
                            config=json.dumps(options), alt=label)
        st._main._enqueue("plotly_chart", proto, layout_config=LayoutConfig(width="stretch", height=320))
    else:
        st.plotly_chart(figure, theme=None, config=options, width="stretch", alt=label)

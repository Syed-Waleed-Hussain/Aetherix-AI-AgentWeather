"""Aetherix AI weather dashboard."""

from html import escape
from importlib.util import find_spec
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from threading import Lock
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.charts import draw_forecast
from dashboard.data import (
    METRICS, alert_rows, champion_rows, comparisons, data_status, forecast_frame,
    local_time, read_object, replay, run_history,
)
from dashboard.live_feed import SOURCE_NAMES, data_facts, load_feed

PAGES = ("Overview", "Forecast", "Alerts", "Report", "Agents", "Models", "Monitoring")
REPORT_SOURCES = {"template": "Written from a fixed template",
                  "template_fallback": "Written from a fixed template after Groq failed",
                  "groq_layout": "Arranged by Groq from forecast facts",
                  "groq_report": "Written by Groq and checked against the forecast values"}
DB = Path(os.environ.get("AETHERIX_AGENT_DB", str(ROOT / "outputs/agents/decisions.sqlite3")))
ARTIFACTS = ROOT / "artifacts"
DEMO = Path(__file__).with_name("demo_snapshot.json")
LOCAL_INPUTS = tuple(ROOT / entry for entry in (
    "data/processed/features.csv", "artifacts/day3_5/selected_models.json",
    "artifacts/day3_5/selected_models.joblib", "artifacts/day5c/champion_selection.json",
    "artifacts/day3_5/test_predictions.csv",
))
AUDIENCES = {"General public": "general", "Outdoor workers": "outdoor_workers",
             "Children and sensitive groups": "sensitive_groups"}

@st.cache_resource(max_entries=1)
def runtime(_root: Path, version: tuple):
    from aetherix_weather.agent_forecast import LocalForecastSource

    return LocalForecastSource(_root), Lock()
    
@st.cache_data(max_entries=24, ttl=300, show_spinner=False)
def evaluation_table(root: Path, family: str, hour: int):
    return comparisons(root, family, hour)

@st.cache_data(show_spinner=False)
def bundled_demo():
    return read_object(DEMO)

@st.cache_data(ttl=300, max_entries=1, show_spinner="Loading the latest forecast")
def public_feed():
    return load_feed()

def status_table(state):
    return pd.DataFrame([
        {"Agent": key.replace("_", " ").title(), "Status": value}
        for key, value in state.get("statuses", {}).items()
    ])


def saved_state(history: list[dict], selected: str | None, snapshot: bool, feed: dict | None = None) -> dict:
    if snapshot:
        if feed:
            return feed["run"]
        configured = os.environ.get("AETHERIX_SNAPSHOT_PATH")
        return read_object(Path(configured)) if configured else bundled_demo()
    if selected:
        return replay(DB, selected)
    configured = os.environ.get("AETHERIX_SNAPSHOT_PATH")
    if configured:
        return read_object(Path(configured))
    newest = next((row for row in history if row["mode"] in {"local", "current"}
                   and row["forecast_status"] in ("ok", "partial") and row["completed_at_utc"]), None)
    return replay(DB, newest["request_id"]) if newest else read_object(ROOT / "outputs/agents/local.json")


def controls(history, snapshot, live=False):
    st.sidebar.markdown('<div class="wordmark">AETHERIX AI</div>', unsafe_allow_html=True)
    page = st.sidebar.radio("Pages", PAGES, label_visibility="collapsed")
    if snapshot:
        st.sidebar.caption("Forecasts are published every hour." if live else "Saved example. The live forecast could not be loaded.")
        return page, None
    runs = {row["request_id"]: row for row in history}
    chosen = st.sidebar.selectbox(
        "Saved run", [None, *runs],
        format_func=lambda key: (
            f"{local_time(runs[key]['issue_utc'])} ({key[:8]})" if key else "Latest saved model run"
        ),
    )
    local_enabled = all(p.is_file() for p in LOCAL_INPUTS[:3]) and find_spec("langgraph") is not None
    with st.sidebar.expander("Run local forecast"):
        audience = st.selectbox("Run audience", list(AUDIENCES))
        groq = st.checkbox("Write the report with free-tier Groq", disabled=not local_enabled)
        if st.button("Run 24-hour forecast", disabled=not local_enabled):
            try:
                from aetherix_weather.agent_reporting import groq_news_report
                from aetherix_weather.agent_workflow import DecisionStore, run_workflow

                if groq:
                    # Reading root-level Streamlit secrets makes them available
                    # to the existing environment-based Groq integration.
                    try:
                        st.secrets.get("GROQ_MODEL")
                    except (FileNotFoundError, ValueError):
                        pass
                version = tuple((p.stat().st_mtime_ns, p.stat().st_size) if p.is_file() else None
                                for p in LOCAL_INPUTS)
                source, lock = runtime(ROOT, version)
                if not lock.acquire(blocking=False):
                    st.info("A forecast is already running. Try again when it finishes.")
                else:
                    try:
                        with st.spinner("Running four weather agents"):
                            result = run_workflow(
                                ROOT, DecisionStore(DB), source=source, audience=AUDIENCES[audience],
                                provider=groq_news_report if groq else None,
                            )
                    finally:
                        lock.release()
                    st.session_state["generated"] = result["request_id"]
                    st.rerun()
            except Exception:
                st.error("Local execution could not complete. Check the local artifacts and runtime.")
        if not local_enabled:
            st.caption("Local model files and LangGraph are required for inference.")
    return page, chosen or st.session_state.get("generated")


HEADINGS = {
    "called_at_utc": "Called (UTC)", "failure": "Failure", "latency_ms": "Latency, ms", "model": "Model", "status": "Status",
    "metric": "Measure", "horizon": "Hours ahead", "drift_type": "Type", "score": "Score", "threshold": "Limit",
    "action": "Action", "time_utc": "Checked (UTC)",
}


def log_table(rows):
    """A stored log with plain headings and timestamps cut to the second."""
    frame = pd.DataFrame(rows)
    for name in ("called_at_utc", "time_utc"):
        if name in frame:
            frame[name] = frame[name].astype(str).str[:19].str.replace("T", " ")
    for name in ("drift_type", "metric"):
        if name in frame:
            frame[name] = frame[name].map(lambda value: METRICS[value][0] if value in METRICS else str(value).replace("_", " "))
    order = [name for name in HEADINGS if name in frame]
    st.dataframe(frame[order + [name for name in frame if name not in order]].rename(columns=HEADINGS), hide_index=True)


def readings(items):
    """Label and value pairs in one wrapping row."""
    st.html('<dl class="readings">' + "".join(
        f"<div><dt>{escape(label)}</dt><dd><strong>{escape(value)}</strong> {escape(unit)}</dd></div>"
        for label, value, unit in items) + "</dl>")


def measures_table(state):
    rows = []
    sources = state.get("model_provenance", {}).get("sources", {})
    for key, (label, unit) in METRICS.items():
        frame = forecast_frame(state, key)
        value = state.get("weather_aqi_inputs", {}).get(key)
        source = sources.get(key, sources.get("air_quality_source", "") if key == "us_aqi" else "")
        spread = not frame.empty and key != "wind_direction_degrees"
        rows.append({
            "Measure": label, "Unit": unit, "Input at issue": value,
            "Input source": SOURCE_NAMES.get(source, source.replace("_", " ")) if value is not None else "Forecast only",
            "Forecast low": frame["value"].min() if spread else None,
            "Forecast high": frame["value"].max() if spread else None,
            "Shape": frame["value"].tolist() if spread else None,
        })
    numbers = {name: st.column_config.NumberColumn(format="%.1f") for name in ("Input at issue", "Forecast low", "Forecast high")}
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={**numbers, "Shape": st.column_config.LineChartColumn(width="small")})


def overview(state):
    st.title("Karachi, next 24 hours")
    forecast = forecast_frame(state, "temperature_c")
    if forecast.empty:
        st.info("No temperature forecast is available for this run.")
    else:
        now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
        ahead = forecast[forecast["valid_at_pkt"] >= now]
        hour = int((ahead if len(ahead) else forecast).iloc[0]["horizon"])
        moment = forecast.loc[forecast["horizon"] == hour, "valid_at_pkt"].iloc[0]
        st.caption(f"Forecast for {moment:%d %b %Y, %H:%M} PKT")
        shown = []
        for key in ("temperature_c", "relative_humidity_percent", "wind_speed_kmh", "rain_occurred", "uv_index", "us_aqi"):
            frame = forecast_frame(state, key)
            value = frame.loc[frame["horizon"] == hour, "value"]
            shown.append((METRICS[key][0], f"{value.iloc[0]:.1f}" if len(value) else "None", "" if key == "uv_index" else METRICS[key][1]))
        readings(shown)
        draw_forecast(forecast, "temperature_c", sky=True)
        st.caption("The line is the forecast temperature in °C. The background is the sky over Karachi at that hour.")
    st.subheader("Alerts")
    for alert in state.get("alerts", [])[:3]:
        st.warning(f"{alert['explanation']} From {local_time(alert['start_utc'])}.")
    if not state.get("alerts"):
        st.write("No measure reaches its alert level in the next 24 hours." if state.get("statuses", {}).get("alert") == "ok"
                 else "Alerts were not checked in this run.")
    st.subheader("Input and forecast, side by side")
    measures_table(state)


def forecast_page(state):
    st.title("24-hour forecast")
    metric = st.selectbox("Measure", list(METRICS), format_func=lambda key: METRICS[key][0],
                          key="forecast_metric")
    frame = forecast_frame(state, metric)
    if frame.empty:
        st.info("No values are available for this measure in the selected run.")
        return
    value = state.get("weather_aqi_inputs", {}).get(metric)
    label, unit = METRICS[metric]
    unit = "" if metric == "uv_index" else unit
    items = [("Input at issue, not a forecast", f"{value:.1f}", unit)] if isinstance(value, (int, float)) else []
    if metric != "wind_direction_degrees":
        items += [("Forecast low", f"{frame['value'].min():.1f}", unit), ("Forecast high", f"{frame['value'].max():.1f}", unit)]
    readings(items)
    st.caption(f"{len(frame)} of {state.get('horizon', 24)} forecast hours, {METRICS[metric][1]}, Karachi time")
    draw_forecast(frame, metric)
    st.subheader("Hourly values")
    st.dataframe(frame, hide_index=True)
    if state.get("coverage_gaps"):
        with st.expander("Missing forecast hours"):
            st.dataframe(state["coverage_gaps"], hide_index=True)


def alerts_page(state):
    st.title("Weather alerts")
    audience = st.selectbox("Audience", list(AUDIENCES))
    alerts = alert_rows(state, AUDIENCES[audience])
    if not alerts:
        st.info("No measure reaches its alert level in the next 24 hours." if state.get("predictions")
                else "Alerts were not checked in this run.")
    for alert in alerts:
        with st.container(border=True):
            st.subheader(METRICS[alert["metric"]][0])
            st.badge(alert["severity"].title(), color="red" if alert["severity"] == "high" else "orange")
            st.write(f"{alert['display_start']} until {alert['display_end']}")
            st.write(f"Peak {alert['peak']:g} {alert['unit']}, alert level {alert['threshold']:g}")
            st.write(f"**{audience}.** {alert['precaution']}")
            st.caption("Forecast by " + (alert["sources"] or "an unrecorded model"))


def report_page(state):
    st.title("Weather report")
    report = state.get("report") or {}
    lines = [escape(line) for line in report.get("text", "").splitlines() if line.strip()]
    if not lines:
        st.info("No report was saved for this run.")
        return
    main, side = st.columns([5, 2], gap="large")
    with main:
        prose = "".join(f'<p class="lead">{line}</p>' for line in lines[2:] if len(line) > 160)
        facts = "".join(f"<li>{line}</li>" for line in lines[2:] if len(line) <= 160)
        st.html(f'<div class="brief"><h2>{lines[0]}</h2><p class="dek">{"".join(lines[1:2])}</p>{prose}<ul>{facts}</ul></div>')
    with side:
        st.caption("Generated")
        st.write(local_time(state.get("completed_at_utc")))
        st.caption("Writing")
        st.write(REPORT_SOURCES.get(report.get("provider"), "Unknown"))
        st.caption("Alert windows")
        st.write(str(report.get("alert_count", 0)))


def model_evidence(snapshot):
    st.subheader("Exploratory data analysis")
    eda = read_object(ROOT / "dashboard/eda_summary.json")
    if eda:
        data = eda["dataset"]
        st.caption(f"{data['row_count']:,} hours, {data['utc_start']} to {data['utc_end']}")
        st.dataframe(pd.DataFrame.from_dict(eda["metric_summary"], orient="index"))
        rain = eda["rain_occurrence"]
        st.write(f"It rained in {rain['positive_hours']:,} of {rain['valid_hours']:,} hours, which is why rain is hard to learn here.")
        with st.expander("Correlations and data provenance"):
            st.dataframe(pd.DataFrame(eda["core_metric_correlations"]))
            st.code(eda["dataset_sha256"])
    if not snapshot:
        plots = sorted((ARTIFACTS / "day3_5/eda").glob("*.png"))
        if plots:
            plot = st.selectbox("EDA plot", plots, format_func=lambda path: path.stem.replace("_", " ").title())
            st.image(str(plot))
    st.subheader("What drives a forecast")
    explanations = read_object(ROOT / "dashboard/shap_summary.json").get("explanations", [])
    if explanations:
        choices = {f"{METRICS[item['metric']][0]}, +{item['horizon']} h": item for item in explanations}
        label = st.selectbox("Explain forecast model", list(choices))
        result = choices[label]
        st.caption(f"SHAP values, {result['method']}, {result['model']}, {result['evaluation_rows']} held-out hours")
        contributions = pd.DataFrame(result["features"]).nlargest(12, "mean_absolute_shap")
        st.bar_chart(contributions.set_index("name")["mean_absolute_shap"], horizontal=True)
        st.caption(result["limitations"])
        with st.expander("Explanation provenance"):
            st.json({key: value for key, value in result.items() if key != "features"})


def performance_page(state, snapshot):
    st.title("Model evaluation")
    st.write("Fixed test results on hours the models had never seen. They do not score today's forecast.")
    family = st.selectbox("Matched test cohort", ["SARIMAX", "LSTM"])
    hour = st.slider("Hours ahead", 1, 24, 1)
    table = (pd.DataFrame(bundled_demo().get("evaluation", {}).get(family, {}).get(str(hour), []))
             if snapshot else evaluation_table(ARTIFACTS, family, hour))
    st.caption(f"Temperature, {family} matched holdout, MAE and RMSE in °C")
    if table.empty:
        st.info("No verified common-cohort results are available for this selection.")
    else:
        st.dataframe(table, hide_index=True)
    model_evidence(snapshot)
    if snapshot:
        st.caption("Archived matched-cohort scores. Full validation and training artifacts are available in the local workspace.")
        with st.expander("Data lineage and provenance"):
            st.json(state.get("model_provenance", {}))
        return
    st.subheader("Validation champions")
    metric = st.selectbox("Champion target", list(METRICS), format_func=lambda key: METRICS[key][0])
    table = champion_rows(ARTIFACTS, metric)
    if table.empty:
        st.caption("The local champion manifest is unavailable.")
    else:
        st.dataframe(table, hide_index=True)
    lstm = read_object(ARTIFACTS / "day4b/lstm_metadata.json")
    loss = lstm.get("training", {}).get("validation_loss_history")
    if loss:
        with st.expander("LSTM training history"):
            st.line_chart(pd.DataFrame({"Epoch": range(1, len(loss) + 1), "Validation scaled MSE": loss}),
                          x="Epoch", y="Validation scaled MSE")
    with st.expander("Data lineage and provenance"):
        st.json(state.get("model_provenance", {}))


def agents_page(state, history, feed=None):
    st.title("Agent run log")
    st.write("What each LangGraph agent did in this run, when, and what it decided.")
    if state.get("decisions"):
        steps = pd.DataFrame(state["decisions"])
        started, finished = (pd.to_datetime(steps[name], utc=True, format="ISO8601") for name in ("started_at_utc", "finished_at_utc"))
        st.dataframe(pd.DataFrame({
            "Agent": steps["agent"].str.replace("_", " ").str.capitalize(), "Status": steps["status"],
            "Started (PKT)": started.dt.tz_convert("Asia/Karachi").dt.strftime("%H:%M:%S"),
            "Time taken, ms": ((finished - started).dt.total_seconds() * 1000).round(),
            "Decision": steps["decision"].str.replace("_", " "),
        }), hide_index=True)
    else:
        st.dataframe(status_table(state), hide_index=True)
        st.caption("This run keeps only the final status of each agent.")
    if state.get("errors"):
        st.warning("At least one agent failed in this run. See the decisions above.")
    failures = [row for row in history if row.get("llm_failure")]
    if failures:
        st.subheader("Failed LLM calls")
        st.dataframe(failures, hide_index=True)
    calls = (feed or {}).get("llm_calls") or state.get("llm_audit", {}).get("attempts", [])
    if calls:
        st.subheader("Language model calls")
        log_table(calls)


def monitoring_page(state, history, snapshot, feed=None):
    st.title("Monitoring")
    if history:
        st.subheader("Recent runs")
        st.dataframe(pd.DataFrame([{
            "Forecast issue": local_time(row.get("issue_utc")), "Forecast": row.get("forecast_status"),
            "Drift": (row.get("drift_status") or "not recorded").replace("_", " "),
        } for row in history]), hide_index=True, height=300)
    st.subheader("Drift in this run")
    drift = state.get("drift", {})
    if drift:
        events = drift.get("events") or (feed or {}).get("drift_events") or []
        feature_count, error_count = drift.get("feature_flag_count"), drift.get("forecast_error_flag_count")
        if feature_count is None:
            feature_count = len(drift.get("affected_features") or [row for row in events if row.get("horizon") is None])
        if error_count is None:
            error_count = len(drift.get("affected_models") or [row for row in events if row.get("horizon") is not None])
        status = drift.get("status", "unavailable")
        st.badge(status.replace("_", " ").capitalize(), color="green" if status == "stable" else "orange")
        st.write(f"{feature_count} input features and {error_count} forecast errors are above their limits. "
                 + drift.get("recommended_action", "Review the evidence below."))
        st.caption("Evaluated " + local_time(drift.get("evaluated_as_of_utc")))
        if events:
            log_table(events)
        if drift.get("features") or drift.get("forecast_errors"):
            with st.expander("All measurements and limits"):
                st.json(drift.get("thresholds", {}))
                st.dataframe(drift.get("features", []), hide_index=True)
                st.dataframe(drift.get("forecast_errors", []), hide_index=True)
    else:
        st.write("No drift check is recorded for this run.")
    st.subheader("Hopsworks records")
    st.markdown("Checked 1 January 2027 by a manual read-back.\n\n"
                "- **Training data.** 17,448 feature rows, 18,528 training hours and 17,754 hours of air-pollution history.\n"
                "- **Run logs.** 4,992 forecasts, 104 agent decisions, 38 language model calls and 286 drift records.\n"
                "- **Model Registry.** 10 of 11 model packages registered. The daily retrained set waits for the free upload limit.")
    if snapshot:
        st.caption("This page does not connect to Hopsworks.")
        return
    sdk = ROOT / ".venv-hopsworks" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if st.button("Check connectivity", disabled=not sdk.is_file()):
        try:
            result = subprocess.run(
                [str(sdk), "-m", "scripts.hopsworks_connection_check"], cwd=ROOT,
                capture_output=True, timeout=12, check=False,
            )
            st.session_state["hops_status"] = "Available" if result.returncode == 0 else "Check failed"
        except (OSError, subprocess.TimeoutExpired):
            st.session_state["hops_status"] = "Unavailable or timed out"
    st.caption("Connectivity: " + st.session_state.get("hops_status", "Unverified in this session"))


def main():
    st.set_page_config(page_title="Aetherix AI | Karachi Weather", layout="wide")
    st.html(Path(__file__).with_name("style.css"))
    local_state = DB.is_file() or (ROOT / "outputs/agents/local.json").is_file() or LOCAL_INPUTS[0].is_file()
    snapshot = os.environ.get("AETHERIX_MODE") == "snapshot" or not local_state
    history = []
    if not snapshot:
        try:
            history = run_history(DB)
        except (sqlite3.Error, ValueError):
            st.warning("The local decision database could not be read.")
    feed = public_feed() if snapshot and not os.environ.get("AETHERIX_SNAPSHOT_PATH") else {}
    history = feed.get("history", history)
    page, selected = controls(history, snapshot, bool(feed))
    try:
        state = saved_state(history, selected, snapshot, feed)
    except (sqlite3.Error, ValueError):
        state = {}
        st.warning("The selected run could not be read.")
    status = data_status(state)
    word, _, rest = status.partition(" ")
    tone = "" if word == "Live" else " past"
    st.markdown(f'<p class="statusline{tone}"><b>{word}</b> {rest}. Issued {local_time(state.get("issue_utc"))}</p>', unsafe_allow_html=True)
    if snapshot and not feed:
        st.caption("This is a past forecast. It does not describe the weather now. The live forecast could not be loaded." if state
                   else "The saved forecast is missing or could not be read.")
    if page == "Agents":
        agents_page(state, history, feed)
    elif page == "Monitoring":
        monitoring_page(state, history, snapshot, feed)
    elif page == "Models":
        performance_page(state, snapshot)
    else:
        (overview, forecast_page, alerts_page, report_page)[PAGES.index(page)](state)
    if state:
        facts = "".join(f"<div><dt>{escape(label)}</dt><dd>{escape(value)}</dd></div>" for label, value in data_facts(state, feed).items())
        st.markdown(f'<dl class="facts">{facts}</dl>', unsafe_allow_html=True)
    st.caption(". ".join([*feed.get("attribution", []), "Built by Syed Waleed Hussain as a 10Pearls internship project",
                          "Forecasts are experimental and do not replace official warnings."]))


if __name__ == "__main__":
    main()

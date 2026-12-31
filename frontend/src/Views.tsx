import { lazy, Suspense, useId, useMemo, useState, type CSSProperties } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowUpRight, CloudRain, Droplets, FileText, Navigation, ShieldAlert, Sun, Thermometer, Wind } from 'lucide-react'
import { AtmosphericLandscape, RingGauge, TelemetryBars, TerrainWaveArtwork } from './BotanicalVisuals'
import {
  audiences, friendly, localTime, metricKeys, metrics, modelName, number, precaution, series,
  type Audience, type Metric, type Run,
} from './data'
import { AgentFlow, Badge, Empty, Heading, JsonDetails, Provenance, providerNames } from './ViewParts'

const ForecastChart = lazy(() => import('./ForecastChart'))
const icons = [Thermometer, Droplets, Wind, Navigation, CloudRain, CloudRain, Sun, Activity]

function Chart({ run, metric, horizon, compact }: { run: Run; metric: Metric; horizon: number; compact?: boolean }) {
  const rows = useMemo(() => series(run, metric, horizon), [run, metric, horizon])
  return rows.length ? <Suspense fallback={<div className={'chart-loading' + (compact ? ' compact' : '')} role="status">
    <span className="chart-skeleton" aria-hidden="true"><i /><i /><i /><i /><i /><i /><i /></span>
    <span className="visually-hidden">Loading forecast chart…</span>
  </div>}>
    <ForecastChart metric={metric} rows={rows} horizon={horizon} compact={compact} />
  </Suspense> : <Empty>No forecast values were recorded for this selection.</Empty>
}

function Sparkline({ values, color }: { values: number[]; color: string }) {
  const key = useId().replace(/[^a-zA-Z0-9]/g, '')
  if (values.length < 2) return null
  const min = Math.min(...values)
  const max = Math.max(...values)
  const spread = max - min || 1
  const points = values.map((value, index) => [
    (index / (values.length - 1)) * 100,
    27 - ((value - min) / spread) * 22,
  ])
  const line = points.map(([x, y], index) => (index ? 'L' : 'M') + x.toFixed(2) + ',' + y.toFixed(2)).join(' ')
  return <svg className="metric-spark" viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true">
    <defs><linearGradient id={'spark' + key} x2="0" y2="1"><stop stopColor={color} stopOpacity=".34" /><stop offset="1" stopColor={color} stopOpacity="0" /></linearGradient></defs>
    <path d={line + ' L100,30 L0,30 Z'} fill={'url(#spark' + key + ')'} />
    <path d={line} fill="none" stroke={color} strokeWidth="1.6" vectorEffect="non-scaling-stroke" />
  </svg>
}

function valueBounds(rows: Run['predictions']) {
  if (!rows.length) return null
  const values = rows.map(row => row.value)
  return { low: Math.min(...values), high: Math.max(...values), count: rows.length }
}

export function Overview({ run }: { run: Run }) {
  const temp = useMemo(() => series(run, 'temperature_c'), [run])
  const humiditySeries = useMemo(() => series(run, 'relative_humidity_percent'), [run])
  const bounds = temp.map(row => row.value)
  const highlight = run.alerts.find(alert => alert.severity === 'high') ?? run.alerts[0]
  const issueTemp = run.weather_aqi_inputs.temperature_c ?? null
  const issueHumidity = run.weather_aqi_inputs.relative_humidity_percent ?? null
  const issueAqi = run.weather_aqi_inputs.us_aqi ?? null
  const issueWind = run.weather_aqi_inputs.wind_speed_kmh ?? null

  return <>
    <Heading section="INTELLIGENCE OVERVIEW" title="Karachi weather intelligence">Review saved issue-hour inputs, forecast outlook and the selected run’s agent outcomes.</Heading>
    <section className="bento-hub" aria-label="Atmospheric summary" data-enter>
      <div className="bento-col">
        <article className="panel bento-gauge-card">
          <div className="panel-head"><div><p className="eyebrow">ISSUE INPUT</p><h2>Humidity</h2></div></div>
          <RingGauge
            value={issueHumidity}
            max={100}
            label="Relative humidity"
            unit="%"
            sublabel={issueHumidity == null ? "Input unavailable" : "At issue time"}
          />
        </article>
        <article className="panel bento-gauge-card">
          <div className="panel-head"><div><p className="eyebrow">ISSUE INPUT</p><h2>Air quality</h2></div></div>
          <RingGauge
            value={issueAqi}
            max={300}
            label="US AQI"
            unit="AQI"
            sublabel={issueAqi == null ? 'Input unavailable' : issueWind != null ? `Wind ${issueWind.toFixed(1)} km/h` :
              run.model_provenance.sources.us_aqi ?? run.model_provenance.sources.air_quality_source ?? 'Source unavailable'}
          />
        </article>
      </div>

      <article className="panel bento-portal-card">
        <div className="panel-head">
          <div><p className="eyebrow">ISSUE CONDITIONS</p><h2>Karachi</h2></div>
          <span className="chip">{run.horizon}H HORIZON</span>
        </div>
        <AtmosphericLandscape
          temperature={issueTemp}
          humidity={issueHumidity}
          aqi={issueAqi}
          label="KARACHI · 24.86°N"
        />
        <div className="portal-footer">
          <span>Asia/Karachi · UTC+05:00</span>
          <span>{bounds.length ? `${number('temperature_c', Math.min(...bounds))}–${number('temperature_c', Math.max(...bounds))} °C` : 'Range unavailable'}</span>
        </div>
      </article>

      <div className="bento-col">
        <article className="panel bento-bars-card">
          <div className="panel-head">
            <div><p className="eyebrow">TEMPERATURE &amp; HUMIDITY</p><h2>{Math.min(12, run.horizon)}-hour profile</h2></div>
            <Link className="icon-link" to="/dashboard/forecast" aria-label="Inspect hourly forecast"><ArrowUpRight size={17} /></Link>
          </div>
          <TelemetryBars temperature={temp} humidity={humiditySeries} horizon={run.horizon} />
        </article>
        <article className="panel bento-status-card">
          <div className="panel-head"><div><p className="eyebrow">AGENT PIPELINE</p><h2>Run summary</h2></div><span className="chip">4 NODES</span></div>
          <div className="bento-mini-stats">
            <div><small>PREDICTIONS</small><strong>{run.predictions.length}</strong></div>
            <div><small>ALERTS</small><strong>{run.alerts.length}</strong></div>
            <div><small>DRIFT</small><strong>{friendly(run.drift.status)}</strong></div>
          </div>
        </article>
      </div>
    </section>

    <section className="panel-grid metrics-grid" aria-label="Saved inputs and forecast values">
      {metricKeys.map((metric, index) => {
        const Icon = icons[index]
        const row = metric === 'rain_occurred' ? series(run, metric, 1)[0] : undefined
        const input = run.weather_aqi_inputs[metric]
        const value = metric === 'rain_occurred' ? row?.value : input
        const values = series(run, metric, run.horizon).map(point => point.value)
        return <article className="panel metric-card" key={metric} data-enter style={{ '--metric': metrics[metric][3] } as CSSProperties}>
          <div className="metric-top">
            <div className="metric-label"><span className="metric-icon"><Icon size={18} /></span>{metrics[metric][0]}</div>
            <span className="metric-index" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
          </div>
          <div className="metric-readout">
            <p className="metric-number">{number(metric, value)} <small>{value == null ? '' : metrics[metric][1]}</small></p>
            {values.length === run.horizon && <Sparkline values={values} color={metrics[metric][3]} />}
          </div>
          <p className="metric-caption">{metric === 'rain_occurred' ? 'First forecast hour' : value == null ? 'Input unavailable' : run.model_provenance.sources[metric] ? friendly(run.model_provenance.sources[metric]) : metric === 'us_aqi' && run.model_provenance.sources.air_quality_source?.includes('modeled') ? 'Saved modeled AQI' : 'Saved input'}</p>
        </article>
      })}
    </section>
    <div className="overview-grid">
      <section className="panel chart-panel has-terrain" data-enter>
        <TerrainWaveArtwork />
        <div className="panel-head"><div><p className="eyebrow">TEMPERATURE</p><h2>Forecast outlook</h2></div>
          <div className="panel-tools"><span className="chip chart-badge">{run.horizon}H WINDOW</span><Link className="icon-link" to="/dashboard/forecast" aria-label="Open detailed forecast"><ArrowUpRight size={19} /></Link></div>
        </div>
        <p>{bounds.length ? number('temperature_c', Math.min(...bounds)) + '–' + number('temperature_c', Math.max(...bounds)) + ' °C across ' + bounds.length + ' forecast hours' : 'Temperature coverage unavailable'} · Karachi time</p>
        <Chart run={run} metric="temperature_c" horizon={run.horizon} compact />
      </section>
      <section className="panel highlight-panel" data-enter>
        <div className="panel-head"><div><p className="eyebrow">PREDICTIVE ALERTS</p><h2>Priority hazard</h2></div><ShieldAlert size={21} /></div>
        {highlight ? <>
          <div className="hazard-meta"><Badge status={highlight.severity} /><span className="mono hazard-time">{localTime(highlight.start_utc)}</span></div>
          <h3>{metrics[highlight.metric][0]}</h3><p>{highlight.explanation}</p>
          <div className="hazard-stats">
            <div><small>PEAK</small><strong>{highlight.peak} <span>{highlight.unit}</span></strong></div>
            <div><small>THRESHOLD</small><strong>{highlight.threshold} <span>{highlight.unit}</span></strong></div>
          </div>
        </> : <Empty>{run.statuses.alert === 'ok' ? 'No alert windows were recorded.' : 'Alert coverage is unavailable.'}</Empty>}
        <Link to="/dashboard/alerts">Open alert center <ArrowUpRight size={16} /></Link>
      </section>
    </div>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">ORCHESTRATION</p><h2>Agent execution</h2></div><Link className="icon-link-text" to="/dashboard/agents">Decision trail <ArrowUpRight size={15} /></Link></div><AgentFlow run={run} /></section>
    <Provenance run={run} />
  </>
}

export function Forecast({ run }: { run: Run }) {
  const [metric, setMetric] = useState<Metric>('temperature_c')
  const [limit, setLimit] = useState(24)
  const horizon = Math.min(limit, run.horizon)
  const rows = series(run, metric, horizon)
  const flat = rows.length > 1 && rows.every(row => row.value === rows[0].value)
  const bounds = valueBounds(rows)
  return <>
    <Heading section="FORECAST INTELLIGENCE" title={run.horizon + '-hour forecast'}>Inspect hourly predictions in Karachi time. The data table includes UTC timestamps and model metadata.</Heading>
    <section className="panel chart-panel" data-enter>
      <div className="panel-head forecast-head"><div><p className="eyebrow">HOURLY MODEL OUTPUT</p><h2>{metrics[metric][0]}</h2></div>
        <div className="forecast-controls">
          <label className="mobile-metric">Metric<select value={metric} onChange={event => setMetric(event.target.value as Metric)}>
            {metricKeys.map(key => <option key={key} value={key}>{metrics[key][0]}</option>)}
          </select></label>
          <label>Horizon<select value={horizon} onChange={event => setLimit(Number(event.target.value))}>
            {[...new Set([6, 12, 24].map(hour => Math.min(hour, run.horizon)))].map(hour => <option key={hour} value={hour}>First {hour} hours</option>)}
          </select></label>
        </div>
      </div>
      <div className="metric-tabs" aria-label="Forecast metric">{metricKeys.map((key, index) => {
        const Icon = icons[index]
        return <button key={key} className={key === metric ? 'selected' : ''} aria-pressed={key === metric} onClick={() => setMetric(key)}><Icon size={14} aria-hidden="true" />{metrics[key][0]}</button>
      })}</div>
      <div className="chart-meta-row" aria-live="polite">
        <p className="chart-meta">{rows.length} of {horizon} hours · {metrics[metric][1]} · Asia/Karachi</p>
        {bounds && <div className="chart-stats" aria-label="Forecast value range">
          <span><small>LOW</small>{number(metric, bounds.low)}</span>
          <span><small>HIGH</small>{number(metric, bounds.high)}</span>
          <span><small>UNITS</small>{metrics[metric][1]}</span>
        </div>}
      </div>
      {flat && <p className="chart-note">All {rows.length} hourly values are {number(metric, rows[0].value)} {metrics[metric][1]}.</p>}
      <Chart run={run} metric={metric} horizon={horizon} />
      {metric === 'wind_direction_degrees' && <p>Wind direction wraps at 360°. A line crossing between the ends of the scale can represent a small directional change.</p>}
    </section>
    <details className="panel detail-block" data-enter><summary>Hourly data and model metadata</summary><div className="table-wrap"><table><thead><tr><th>Horizon</th><th>Valid time · PKT</th><th>Valid time · UTC</th><th>{metrics[metric][1]}</th><th>Model</th><th>Artifact</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.horizon}><td>+{row.horizon} h</td><td>{localTime(row.valid_at_utc)}</td><td>{row.valid_at_utc}</td><td>{number(metric, row.value)}</td><td>{modelName(row.model.name)}{row.physical_bounds_applied && ' · bounded'}</td><td>{row.model.artifact ?? 'Unavailable'}</td></tr>)}</tbody>
    </table></div></details>
    {rows.length > 0 && <JsonDetails label="Model lineage and feature schemas" value={[...new Map(rows.map(row => [JSON.stringify(row.model), row.model])).values()]} />}
    {run.coverage_gaps.length > 0 && <JsonDetails label="Forecast coverage gaps" value={run.coverage_gaps} />}
    {run.forecast_fallbacks.length > 0 && <JsonDetails label="Seasonal model fallbacks" value={run.forecast_fallbacks} />}
    <Provenance run={run} />
  </>
}

export function Alerts({ run }: { run: Run }) {
  const [audience, setAudience] = useState<Audience>('general')
  const [severity, setSeverity] = useState('all')
  const [metric, setMetric] = useState('all')
  const rows = run.alerts.filter(alert => (severity === 'all' || severity === alert.severity) && (metric === 'all' || metric === alert.metric))
    .sort((a, b) => Date.parse(a.start_utc) - Date.parse(b.start_utc))
  return <>
    <Heading section="ALERT CENTER" title="Predictive hazard timeline">Review model-triggered windows in Karachi time and select precautions for your audience.</Heading>
    <div className="panel filters" data-enter>
      <div className="filter-fields">
        <label>Severity<select value={severity} onChange={e => setSeverity(e.target.value)}><option value="all">All severities</option><option value="high">High</option><option value="elevated">Elevated</option></select></label>
        <label>Metric<select value={metric} onChange={e => setMetric(e.target.value)}><option value="all">All metrics</option>{metricKeys.map(key => <option value={key} key={key}>{metrics[key][0]}</option>)}</select></label>
        <label>Audience<select value={audience} onChange={e => setAudience(e.target.value as Audience)}>{Object.entries(audiences).map(([id, text]) => <option value={id} key={id}>{text}</option>)}</select></label>
      </div>
      {(severity !== 'all' || metric !== 'all') && <button className="text-button" onClick={() => { setSeverity('all'); setMetric('all') }}>Clear filters</button>}
    </div>
    <p className="result-count" aria-live="polite">{rows.length} alert {rows.length === 1 ? 'window' : 'windows'}</p>
    {rows.length ? <ol className="alert-timeline">{rows.map(alert =>
      <li className="panel alert-card" key={alert.type + alert.start_utc} data-enter data-severity={alert.severity}>
        <div className="panel-head"><div><p className="eyebrow">FORECAST THRESHOLD</p><h2>{metrics[alert.metric][0]}</h2></div><Badge status={alert.severity} /></div>
        <p className="mono alert-window">{localTime(alert.start_utc)} → {localTime(alert.end_utc_exclusive)} (end exclusive)</p>
        <p>{alert.explanation}</p>
        <div className="alert-stats">
          <div><small>PEAK</small><strong>{alert.peak} <span>{alert.unit}</span></strong></div>
          <div><small>THRESHOLD</small><strong>{alert.threshold} <span>{alert.unit}</span></strong></div>
        </div>
        <div className="precaution"><ShieldAlert size={18} /><div><strong>{audiences[audience]}</strong><p>{precaution(alert, audience)}</p></div></div>
        <details className="detail-block"><summary>Alert provenance</summary><p>Origin · LangGraph Alert Agent</p><p>Forecast model{alert.models.length > 1 ? 's' : ''} · {alert.models.map(m => modelName(m.name)).join(', ') || 'Unavailable'}</p><p className="mono">{alert.start_utc} → {alert.end_utc_exclusive} UTC</p></details>
      </li>)}</ol> : <div className="panel"><Empty>{run.statuses.alert !== 'ok' ? 'Alert coverage is unavailable.' : run.alerts.length ? 'No alert windows match these filters.' : 'No alert windows were recorded.'}</Empty></div>}
  </>
}

export function Reports({ run }: { run: Run }) {
  const report = run.report
  return <>
    <Heading section="AI WEATHER REPORTS" title="Karachi weather outlook">Read the Weather Report Agent’s saved narrative with its original forecast and alert context.</Heading>
    <article className="panel report-panel" data-enter>
      <div className="panel-head"><div className="report-identity"><span className="report-icon"><FileText size={22} /></span><div><p className="eyebrow">EXECUTIVE OUTLOOK</p><h2>Weather brief</h2></div></div><Badge status={run.statuses.weather_report} /></div>
      {report ? <><div className="report-meta"><span className="chip">{providerNames[report.provider] ?? 'Provider unavailable'}</span><span>{report.alert_count} recorded alert {report.alert_count === 1 ? 'window' : 'windows'}</span><span>Report timestamps in {report.text.includes('PKT') ? 'Karachi time' : 'UTC'}</span></div>
        <div className="report-text">{report.text.split('\n').filter(Boolean).map((line, index) => <p key={index}>{line}</p>)}</div></> : <Empty>No report has been saved for this run.</Empty>}
    </article>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">SIGNAL REVIEW</p><h2>Risk highlights</h2></div><Link className="icon-link-text" to="/dashboard/alerts">Alert center <ArrowUpRight size={15} /></Link></div>
      {run.alerts.length ? <ul className="risk-list">{run.alerts.map(alert => <li key={alert.type + alert.start_utc}><Badge status={alert.severity} /> <span>{alert.explanation} {alert.precaution}</span></li>)}</ul>
        : <Empty>{run.statuses.alert === 'ok' ? 'No alert windows were recorded.' : 'Alert coverage unavailable.'}</Empty>}
    </section>
    <Provenance run={run} />
  </>
}

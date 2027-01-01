import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  ALERT_LEVELS, audiences, displayValue, localTime, metricKeys, metrics, modelName, number, precaution, series,
  type Audience, type Metric, type Run,
} from './data'
import ForecastChart from './ForecastChart'
import { sourceName } from './live'
import SkyBand, { HourReadout, usePickedHour } from './SkyBand'
import { AgentTrace, Badge, Empty, Heading, JsonDetails, Provenance, Section, providerNames } from './ViewParts'

function bounds(rows: Run['predictions']) {
  if (!rows.length) return null
  const high = rows.reduce((best, row) => row.value > best.value ? row : best)
  return { low: Math.min(...rows.map(row => row.value)), high: high.value, peak: high }
}

function Spark({ values }: { values: number[] }) {
  if (values.length < 2) return null
  const low = Math.min(...values)
  const spread = Math.max(...values) - low
  const path = values.map((value, i) => `${i ? 'L' : 'M'}${(i / (values.length - 1) * 100).toFixed(1)},${(spread ? 22 - (value - low) / spread * 20 : 12).toFixed(1)}`).join('')
  return <svg className="spark" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><path d={path} /></svg>
}

export function Overview({ run }: { run: Run }) {
  const { index, point, setPicked } = usePickedHour(run)
  const highlight = run.alerts.find(alert => alert.severity === 'high') ?? run.alerts[0]
  return <>
    <Heading title="Karachi, next 24 hours">Move across the band to read any hour. The line is the forecast temperature, over the sky at that time of day.</Heading>
    <section className="instrument" aria-label="24-hour outlook">
      {point && <div className="instrument-head" aria-live="polite">
        <div className="hero-hour"><time dateTime={point.valid_at_utc}>{localTime(point.valid_at_utc)}</time><strong>{number('temperature_c', point.value)}<small> °C</small></strong></div>
        <HourReadout run={run} index={index} />
      </div>}
      <SkyBand run={run} index={index} onPick={setPicked} height={300} bottom={.7} detail />
    </section>

    <section className="block" aria-label="Saved inputs and forecast values">
      <div className="block-head"><h2>Input and forecast, side by side</h2><div className="block-note"><Link to="/dashboard/forecast">Hourly charts</Link></div></div>
      <div className="table-wrap"><table className="measures">
        <thead><tr><th>Measure</th><th className="numeric">Input at issue</th><th>Input source</th><th className="numeric">Forecast low</th><th className="numeric">Forecast high</th><th>High at</th><th>Shape</th></tr></thead>
        <tbody>{metricKeys.map(metric => {
          const rows = series(run, metric)
          const range = bounds(rows)
          const input = run.weather_aqi_inputs[metric]
          const source = run.model_provenance.sources[metric] ?? (metric === 'us_aqi' ? run.model_provenance.sources.air_quality_source : undefined)
          const direction = metric === 'wind_direction_degrees'
          return <tr key={metric}><th scope="row">{metrics[metric][0]} <small>{metrics[metric][1]}</small></th>
            <td className="numeric"><strong>{number(metric, input)}</strong></td><td>{input == null ? 'Forecast only' : sourceName(source)}</td>
            <td className="numeric">{direction ? '' : number(metric, range?.low)}</td><td className="numeric">{direction ? '' : number(metric, range?.high)}</td>
            <td>{direction || !range || range.low === range.high ? '' : localTime(range.peak.valid_at_utc, true)}</td><td>{!direction && <Spark values={rows.map(row => row.value)} />}</td></tr>
        })}</tbody>
      </table></div>
    </section>

    <div className="split">
      <Section title="Alerts" note={<Link to="/dashboard/alerts">All alerts</Link>}>
        {highlight ? <div className="alert-brief"><p><Badge status={highlight.severity} /> <strong>{metrics[highlight.metric][0]}</strong></p><p>{highlight.explanation}</p><p className="quiet">From {localTime(highlight.start_utc)}. Peak {highlight.peak} {highlight.unit}.</p></div>
          : <Empty>{run.statuses.alert === 'ok' ? 'No measure reaches its alert level in the next 24 hours.' : 'Alerts were not checked in this run.'}</Empty>}
      </Section>
      <Section title="Agents in this run" note={<Link to="/dashboard/agents">Run log</Link>}><AgentTrace run={run} /></Section>
    </div>
    <Provenance run={run} />
  </>
}

const metricNotes: Partial<Record<Metric, string>> = {
  precipitation_mm: 'Rain amount is the weakest forecast. A day ahead it scores worse than always guessing the average.',
  rain_occurred: 'The chance that any rain falls in that hour.',
  relative_humidity_percent: 'Very high humidity is often missed more than a few hours ahead.',
  wind_direction_degrees: 'The direction the wind blows from. North appears at both the top and the bottom, so a jump between them can be a small change.',
  us_aqi: 'Based on modeled air-quality data, not on a monitoring station in Karachi.',
}

export function Forecast({ run }: { run: Run }) {
  const [metric, setMetric] = useState<Metric>('temperature_c')
  const [limit, setLimit] = useState(24)
  const horizon = Math.min(limit, run.horizon)
  const rows = useMemo(() => series(run, metric, horizon), [run, metric, horizon])
  const range = bounds(rows)
  const [name, unit] = metrics[metric]
  const flat = rows.length > 1 && rows.every(row => row.value === rows[0].value)
  const input = run.weather_aqi_inputs[metric]
  return <>
    <Heading title={run.horizon + '-hour forecast'}>Choose a measure. Times are in Karachi time.</Heading>
    <section className="workbench">
      <div className="metric-list" role="group" aria-label="Measure">{metricKeys.map(key => {
        const span = bounds(series(run, key))
        return <button key={key} aria-pressed={key === metric} onClick={() => setMetric(key)}><span>{metrics[key][0]}</span>
          <small>{!span ? 'No data' : key === 'wind_direction_degrees' ? 'Hourly' : number(key, span.low) === number(key, span.high) ? number(key, span.low) + ' ' + metrics[key][1] : number(key, span.low) + ' to ' + number(key, span.high) + (key === 'uv_index' ? '' : ' ' + metrics[key][1])}</small></button>
      })}</div>
      <div className="bench">
        <div className="bench-head">
          <div><h2>{name}</h2><p className="quiet">{rows.length} of {horizon} hours in {unit}</p></div>
          {range && metric !== 'wind_direction_degrees' && <dl className="range" aria-label="Forecast value range"><div><dt>Low</dt><dd>{number(metric, range.low)}</dd></div><div><dt>High</dt><dd>{number(metric, range.high)}</dd></div></dl>}
          <label>Horizon<select value={horizon} onChange={event => setLimit(Number(event.target.value))}>
            {[...new Set([6, 12, 24].map(hour => Math.min(hour, run.horizon)))].map(hour => <option key={hour} value={hour}>First {hour} hours</option>)}
          </select></label>
        </div>
        {rows.length ? <ForecastChart metric={metric} rows={rows} horizon={horizon} issue={run.issue_utc} input={input} /> : <Empty>This run has no forecast for {name.toLowerCase()}.</Empty>}
        <p className="quiet">{input != null && <><i className="origin-key" aria-hidden="true" /> The hollow point is the input at issue time. Everything after it is forecast. </>}{metricNotes[metric]}</p>
        {flat && <p>All {rows.length} hourly values are {number(metric, rows[0].value)} {unit}.</p>}
      </div>
    </section>
    <Section title="Hourly values">
      <div className="table-wrap"><table><thead><tr><th>Ahead</th><th>Karachi time</th><th>UTC</th><th className="numeric">{unit}</th><th>Model</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.horizon}><td>+{row.horizon} h</td><td>{localTime(row.valid_at_utc)}</td><td>{row.valid_at_utc.slice(0, 16).replace('T', ' ')}</td><td className="numeric"><strong>{number(metric, row.value)}</strong></td><td>{modelName(row.model.name)}{row.physical_bounds_applied && ', limited to the valid range'}</td></tr>)}</tbody>
      </table></div>
    </Section>
    {rows.length > 0 && <JsonDetails label="Model files and feature versions" value={[...new Map(rows.map(row => [JSON.stringify(row.model), row.model])).values()]} />}
    {run.coverage_gaps.length > 0 && <JsonDetails label="Missing forecast hours" value={run.coverage_gaps} />}
    {run.forecast_fallbacks.length > 0 && <JsonDetails label="Hours that used the seasonal baseline" value={run.forecast_fallbacks} />}
    <Provenance run={run} />
  </>
}

function Margins({ run }: { run: Run }) {
  return <Section title="How close each measure comes" note="Forecast peak against the alert levels">
    <ul className="margins">{(Object.keys(ALERT_LEVELS) as Metric[]).map(metric => {
      const range = bounds(series(run, metric))
      if (!range) return null
      const [elevated, high] = ALERT_LEVELS[metric]!
      const tone = range.high >= high ? 'bad' : range.high >= elevated ? 'warn' : ''
      return <li key={metric}><span>{metrics[metric][0]}</span>
        <span className="gauge" aria-hidden="true"><i className={tone} style={{ width: Math.min(100, Math.max(0, range.high / high * 100)) + '%' }} /><b style={{ left: elevated / high * 100 + '%' }} /></span>
        <span className="numeric"><strong>{number(metric, range.high)}</strong> of {displayValue(metric, elevated)} {metric === 'uv_index' ? '' : metrics[metric][1]}</span></li>
    })}</ul>
    <p className="quiet">The mark is the elevated level. The end of the bar is the high level. Wind direction has its own rule for sudden shifts.</p>
  </Section>
}

export function Alerts({ run }: { run: Run }) {
  const [audience, setAudience] = useState<Audience>('general')
  const [severity, setSeverity] = useState('all')
  const [metric, setMetric] = useState('all')
  const rows = run.alerts.filter(alert => (severity === 'all' || severity === alert.severity) && (metric === 'all' || metric === alert.metric))
    .sort((a, b) => Date.parse(a.start_utc) - Date.parse(b.start_utc))
  const start = Date.parse(run.issue_utc ?? '')
  const place = (time: string) => Math.min(100, Math.max(0, (Date.parse(time) - start) / (run.horizon * 36_000)))
  return <>
    <Heading title="Weather alerts">Hours when a forecast reaches its alert level, with advice for the people affected.</Heading>
    <div className="filters">
      <label>Audience<select value={audience} onChange={e => setAudience(e.target.value as Audience)}>{Object.entries(audiences).map(([id, text]) => <option value={id} key={id}>{text}</option>)}</select></label>
      <label>Severity<select value={severity} onChange={e => setSeverity(e.target.value)}><option value="all">All severities</option><option value="high">High</option><option value="elevated">Elevated</option></select></label>
      <label>Measure<select value={metric} onChange={e => setMetric(e.target.value)}><option value="all">All measures</option>{metricKeys.map(key => <option value={key} key={key}>{metrics[key][0]}</option>)}</select></label>
      {(severity !== 'all' || metric !== 'all') && <button onClick={() => { setSeverity('all'); setMetric('all') }}>Clear filters</button>}
    </div>
    <p className="count" aria-live="polite">{rows.length} alert {rows.length === 1 ? 'window' : 'windows'}</p>
    {rows.length ? <ol className="alerts">{rows.map(alert => <li key={alert.type + alert.start_utc} data-severity={alert.severity}>
      <div className="alert-head"><h2>{metrics[alert.metric][0]}</h2><Badge status={alert.severity} /><span>Peak {alert.peak} {alert.unit}, alert level {alert.threshold}</span></div>
      <p className="alert-when">{localTime(alert.start_utc)} until {localTime(alert.end_utc_exclusive)}</p>
      <span className="window" aria-hidden="true"><i style={{ left: place(alert.start_utc) + '%', right: 100 - place(alert.end_utc_exclusive) + '%' }} /></span>
      <p>{alert.explanation}</p>
      <p className="advice"><strong>{audiences[audience]}</strong><span>{precaution(alert, audience)}</span></p>
      <p className="quiet">Forecast by {alert.models.map(m => modelName(m.name)).join(', ') || 'an unrecorded model'}</p>
    </li>)}</ol> : <Empty>{run.statuses.alert !== 'ok' ? 'Alerts were not checked in this run.' : run.alerts.length ? 'No alert windows match these filters.' : 'No measure reaches its alert level in the next 24 hours, so no precautions are advised.'}</Empty>}
    <Margins run={run} />
  </>
}

export function Reports({ run }: { run: Run }) {
  const report = run.report
  const lines = report?.text.split('\n').filter(Boolean) ?? []
  const [title, dek, ...rest] = lines
  const prose = rest.filter(line => line.length > 160)
  const facts = rest.filter(line => line.length <= 160)
  return <div className="editorial">
    <article className="story">
      <h1>Weather report</h1>
      {report ? <>
        <h2>{title}</h2>
        {dek && <p className="dek">{dek}</p>}
        {prose.map(line => <p className="lead" key={line}>{line}</p>)}
        <h3>Key figures</h3>
        <ul>{facts.map(line => <li key={line}>{line}</li>)}</ul>
      </> : <Empty>No report was saved for this run.</Empty>}
    </article>
    <aside>
      <h2>About this report</h2>
      <dl className="facts">
        <dt>Generated</dt><dd>{localTime(run.completed_at_utc)}</dd>
        <dt>Forecast issued</dt><dd>{localTime(run.issue_utc)}</dd>
        {report && <><dt>Writing</dt><dd>{providerNames[report.provider] ?? 'Unknown'}</dd><dt>Alert windows</dt><dd>{report.alert_count}</dd></>}
        <dt>Status</dt><dd><Badge status={run.statuses.weather_report} /></dd>
      </dl>
      <h2>Hazards and advice</h2>
      {run.alerts.length ? run.alerts.map(alert => <div className="advice-group" key={alert.type + alert.start_utc}>
        <p><Badge status={alert.severity} /> <strong>{metrics[alert.metric][0]}</strong> from {localTime(alert.start_utc)}</p>
        <dl className="facts">{(Object.keys(audiences) as Audience[]).map(key => <div className="fact-pair" key={key}><dt>{audiences[key]}</dt><dd>{precaution(alert, key)}</dd></div>)}</dl>
      </div>) : <p>{run.statuses.alert === 'ok' ? 'No alert level is reached, so there is no specific advice for the public, outdoor workers or sensitive groups.' : 'Alerts were not checked in this run.'}</p>}
      <p><Link to="/dashboard/alerts">See how close each measure comes</Link></p>
    </aside>
  </div>
}

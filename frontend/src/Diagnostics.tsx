import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Cloud, Database, Gauge, Package, RefreshCw, ShieldCheck, Waypoints } from 'lucide-react'
import {
  agentNames, apiBase, archivedEvaluation, friendly, localTime, metricKeys, metrics, modelName, readApi,
  type Cohort, type Evaluation, type Metric, type Mlops as MlopsData, type Run, type RunSummary, type Score,
} from './data'
import type { DriftEvent, LlmCall } from './live'
import { AgentFlow, Badge, Empty, Heading, JsonDetails, Provenance, providerNames } from './ViewParts'
import edaSnapshot from './data/eda_summary.json'
import shapSnapshot from './data/shap_summary.json'

const evidenceLabels: Record<string, string> = {
  pm2_5_ug_m3: 'PM2.5 (µg/m³)', precipitation_mm: 'Precipitation (mm)',
  relative_humidity_percent: 'Humidity (%)', temperature_c: 'Temperature (°C)',
  us_aqi: 'US AQI', uv_index: 'UV index', wind_direction_degrees: 'Wind direction (°)',
  wind_speed_kmh: 'Wind speed (km/h)',
}

type Evidence = { eda?: Partial<typeof edaSnapshot>; plots: string[]; shap: typeof shapSnapshot.explanations }

function ModelEvidence({ online }: { online: boolean }) {
  const [selected, setSelected] = useState(0)
  const [plot, setPlot] = useState('')
  const query = useQuery({ queryKey: ['model-evidence'], enabled: online,
    queryFn: ({ signal }) => readApi<Evidence>('model-evidence', signal) })
  const evidence = online ? query.data : undefined
  const [failedPlot, setFailedPlot] = useState('')
  const eda = evidence?.eda?.dataset ? evidence.eda : edaSnapshot
  const explanations = evidence?.shap.length ? evidence.shap : shapSnapshot.explanations
  const shown = explanations[selected] ?? explanations[0]
  const rows = [...shown.features].sort((a, b) => b.mean_absolute_shap - a.mean_absolute_shap).slice(0, 12)
  const shownPlot = evidence?.plots.includes(plot) ? plot : evidence?.plots[0]
  return <>
    {online && query.isError && <p className="notice" role="status">Local evidence unavailable. Showing bundled summaries.</p>}
    <section className="panel evidence" data-enter>
      <div className="panel-head"><h2>Exploratory data analysis</h2><span className="chip">{eda === edaSnapshot ? 'Bundled summary' : 'Local summary'}</span></div>
      <p>{eda.dataset?.row_count.toLocaleString()} hourly rows · {localTime(eda.dataset?.utc_start)} to {localTime(eda.dataset?.utc_end)}</p>
      <div className="table-wrap"><table><thead><tr><th>Metric</th><th>Hours</th><th>Minimum</th><th>Maximum</th></tr></thead>
        <tbody>{Object.entries(eda.metric_summary ?? {}).map(([key, row]) => <tr key={key}>
          <td>{evidenceLabels[key] ?? friendly(key)}</td><td>{row.count.toLocaleString()}</td>
          <td>{'minimum' in row ? row.minimum.toFixed(2) : '—'}</td>
          <td>{'maximum' in row ? row.maximum.toFixed(2) : '—'}</td>
        </tr>)}</tbody></table></div>
      <p>Hours with recorded rain · {eda.rain_occurrence?.positive_hours.toLocaleString()} of {eda.rain_occurrence?.valid_hours.toLocaleString()}</p>
      {shownPlot && <><label>EDA plot<select value={shownPlot} onChange={event => setPlot(event.target.value)}>
        {evidence?.plots.map(name => <option key={name} value={name}>{friendly(name)}</option>)}
      </select></label>
        {failedPlot === shownPlot ? <Empty>Plot unavailable. The summary above is still available.</Empty> :
          <img key={shownPlot} loading="lazy" onError={() => setFailedPlot(shownPlot)} style={{ display: 'block', width: '100%', marginTop: '1rem' }} src={apiBase + '/api/model-evidence/plots/' + shownPlot} alt={friendly(shownPlot)} />}
      </>}
      <JsonDetails label="EDA provenance and correlations" value={{ dataset_sha256: eda.dataset_sha256, correlations: eda.core_metric_correlations }} />
    </section>
    <section className="panel evidence" data-enter>
      <div className="panel-head"><h2>SHAP feature contributions</h2><span className="chip">{explanations === shapSnapshot.explanations ? 'Bundled summary' : 'Local summary'}</span></div>
      <p>Larger bars indicate a stronger average influence on this model’s output. They do not show the direction of the effect.</p>
      <label>Saved model<select value={explanations[selected] ? selected : 0} onChange={event => setSelected(Number(event.target.value))}>
        {explanations.map((item, i) => <option value={i} key={item.metric + item.horizon}>{evidenceLabels[item.metric] ?? friendly(item.metric)} · +{item.horizon} h</option>)}
      </select></label>
      <p>{shown.method} · {modelName(shown.model)} · {shown.evaluation_rows} held-out hours</p>
      <div className="table-wrap"><table className="shap-table"><thead><tr><th>Feature</th><th>Mean absolute SHAP</th></tr></thead>
        <tbody>{rows.map(row => <tr key={row.name}><td>{row.name}</td><td>
          <meter aria-label={row.name + ' mean absolute SHAP'} min={0} max={rows[0].mean_absolute_shap || 1} value={row.mean_absolute_shap} /> {row.mean_absolute_shap.toFixed(4)}
        </td></tr>)}</tbody></table></div>
      <p>{shown.limitations}</p>
      <JsonDetails label="Explanation provenance" value={{ dataset_sha256: shown.dataset_sha256,
        artifact_sha256: shown.artifact_sha256, feature_schema_sha256: shown.feature_schema_sha256,
        max_additivity_error: shown.max_additivity_error }} />
    </section>
  </>
}

function bestValues(scores: Score[]) {
  const mae = scores.map(row => row.mae).filter((value): value is number => value !== null)
  const rmse = scores.map(row => row.rmse).filter((value): value is number => value !== null)
  const r2 = scores.map(row => row.r2).filter((value): value is number => value !== null)
  return {
    mae: mae.length ? Math.min(...mae) : null,
    rmse: rmse.length ? Math.min(...rmse) : null,
    r2: r2.length ? Math.max(...r2) : null,
  }
}

function ScoreTable({ scores }: { scores: Score[] }) {
  const best = bestValues(scores)
  return scores.length ? <div className="table-wrap"><table className="score-table"><thead><tr><th>Model family</th><th>Sample size</th><th>MAE · °C</th><th>RMSE · °C</th><th>R²</th></tr></thead><tbody>
    {scores.map(row => <tr key={row.model}><td>{modelName(row.model)}</td><td className="numeric">{row.n.toLocaleString('en-GB')}</td>{([row.mae, row.rmse, row.r2]).map((value, i) => <td key={i} className={'numeric' + (value !== null && value === [best.mae, best.rmse, best.r2][i] ? ' best' : '')}>{value === null ? '—' : value.toFixed(3)}</td>)}</tr>)}
  </tbody></table></div> : <Empty>No comparable scores are available for this selection.</Empty>
}

export function Models({ online }: { online: boolean }) {
  const [cohort, setCohort] = useState<Cohort>('LSTM')
  const [hour, setHour] = useState(1)
  const [metric, setMetric] = useState<Metric>('temperature_c')
  const query = useQuery({ queryKey: ['models', cohort, hour, metric], enabled: online,
    queryFn: ({ signal }) => readApi<Evaluation>('models?' + new URLSearchParams({ cohort, horizon: String(hour), metric }), signal) })
  const data = online && query.data ? query.data : archivedEvaluation(cohort, hour)
  const best = bestValues(data.scores)
  return <>
    <Heading section="MODEL INTELLIGENCE" title="Model evaluation">Compare temperature errors within each verified cohort and inspect validation-selected champions.</Heading>
    <section className="panel" data-enter>
      <div className="panel-head"><div><p className="eyebrow">TEMPERATURE · TEST SPLIT</p><h2>{cohort} matched holdout</h2></div><span className="chip">{data.source === 'bundled' ? 'Bundled evidence' : 'Local artifacts'}</span></div>
      <div className="filters"><label>Test cohort<select value={cohort} onChange={e => setCohort(e.target.value as Cohort)}><option>LSTM</option><option>SARIMAX</option></select></label>
        <label>Forecast horizon<select value={hour} onChange={e => setHour(Number(e.target.value))}>{Array.from({ length: 24 }, (_, i) => <option key={i} value={i + 1}>+{i + 1} h</option>)}</select></label></div>
      <p>The {cohort} cohort uses matched issue and target timestamps for the rows below. Each cohort has its own sample.</p>
      {best.mae !== null && <div className="model-summary">
        <div><small>LOWEST MAE</small><strong>{best.mae.toFixed(3)} <span>°C</span></strong></div>
        <div><small>LOWEST RMSE</small><strong>{best.rmse?.toFixed(3) ?? '—'} <span>°C</span></strong></div>
        <div><small>BEST R²</small><strong>{best.r2?.toFixed(3) ?? '—'}</strong></div>
      </div>}
      {query.isError && online && <p className="notice">Local evaluation unavailable. Showing bundled evidence.</p>}
      <ScoreTable scores={data.scores} />
      <p className="mono wrap hash-line">Test dataset SHA-256 · {data.dataset_sha256 ?? 'Unavailable'}</p>
    </section>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">TEMPERATURE · VALIDATION SPLIT</p><h2>Classical candidate scores</h2></div></div>
      {data.validation_scores.length ? <ScoreTable scores={data.validation_scores} /> : <Empty>Validation tables require the local evaluation artifacts.</Empty>}
      {data.validation_scores.length > 0 && <p className="mono wrap hash-line">Validation dataset SHA-256 · {data.validation_dataset_sha256 ?? 'Unavailable'}</p>}
    </section>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">VALIDATION SELECTION</p><h2>Champion manifest</h2></div>
      <label>Champion metric<select value={metric} onChange={e => setMetric(e.target.value as Metric)}>{metricKeys.map(key => <option value={key} key={key}>{metrics[key][0]}</option>)}</select></label></div>
      {data.champions.some(row => row.hour === hour) ? <div className="table-wrap"><table><thead><tr><th>Horizon</th><th>Champion</th><th>Validation measure</th><th>Score</th><th>Selection decision</th></tr></thead>
        <tbody>{data.champions.filter(row => row.hour === hour).map(row => <tr key={row.hour}><td>+{row.hour} h</td><td>{modelName(row.name)}</td><td>{friendly(row.metric)}</td><td className="numeric">{row.score.toFixed(3)}</td><td>{friendly(row.reason)}</td></tr>)}</tbody></table></div>
        : <Empty>Champion selection for this metric requires the local manifest.</Empty>}
      {data.champions.length > 0 && <p className="mono wrap hash-line">Champion dataset SHA-256 · {data.champion_dataset_sha256 ?? 'Unavailable'}</p>}
    </section>
    <ModelEvidence online={online} />
  </>
}

function Drift({ run }: { run: Run }) {
  const drift = run.drift
  const events = (drift.events ?? []) as DriftEvent[]
  return <section className="panel drift-panel" data-enter>
    <div className="panel-head"><div><p className="eyebrow">MONITORING SIGNAL</p><h2>Drift evidence</h2></div><Badge status={drift.status} /></div>
    <p>Evaluated as of {localTime(drift.evaluated_as_of_utc)}</p>
    <div className="drift-stats">
      <div><small>FEATURE FLAGS</small><strong>{drift.feature_flag_count ?? drift.affected_features?.length ?? '—'}</strong></div>
      <div><small>TARGET / HORIZON</small><strong>{drift.forecast_error_flag_count ?? drift.affected_models?.length ?? '—'}</strong></div>
      <div><small>MANUAL REVIEW</small><strong className="small">{drift.retraining_review_requested == null ? 'Unavailable' : drift.retraining_review_requested ? 'Requested' : 'Not requested'}</strong></div>
    </div>
    {drift.recommended_action && <p>{drift.recommended_action}</p>}
    {events.length > 0 && <div className="table-wrap"><table><thead><tr><th>Time</th><th>Metric</th><th>Drift type</th><th>Score</th><th>Threshold</th><th>Action taken</th></tr></thead>
      <tbody>{events.map(row => <tr key={row.drift_type + row.metric + (row.horizon ?? '')}><td>{localTime(row.time_utc)}</td><td>{friendly(row.metric)}{row.horizon ? ` · +${row.horizon} h` : ''}</td><td>{friendly(row.drift_type)}</td><td className="numeric">{row.score?.toFixed(2) ?? '—'}</td><td className="numeric">{row.threshold}</td><td>{row.action}</td></tr>)}</tbody></table></div>}
    {Boolean(drift.features?.length || drift.forecast_errors?.length) && <JsonDetails label="Measurements and thresholds" value={{ thresholds: drift.thresholds, features: drift.features, forecast_errors: drift.forecast_errors }} />}
  </section>
}

export function Operations({ run, history, calls = [], online, select }: { run: Run; history?: RunSummary[]; calls?: LlmCall[]; online: boolean; select: (id: string) => void }) {
  return <>
    <Heading section="AGENT OPERATIONS" title="LangGraph execution">Follow the recorded Forecast, Alert, Weather Report and Drift Detection nodes.</Heading>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">WORKFLOW STATE</p><h2>Agent execution flow</h2></div><span className="chip"><Waypoints size={13} aria-hidden="true" />4-NODE GRAPH</span></div>
      <AgentFlow run={run} /><p className="mono wrap hash-line">Run ID · {run.request_id ?? 'Unavailable in bundled snapshot'}</p>
      <div className="exec-stats">
        <div><small>ISSUE INPUTS</small><strong>{Object.keys(run.weather_aqi_inputs).length}</strong></div>
        <div><small>PREDICTIONS</small><strong>{run.predictions.length}</strong></div>
        <div><small>ALERT WINDOWS</small><strong>{run.alerts.length}</strong></div>
        <div><small>REPORT</small><strong className="small">{run.report ? providerNames[run.report.provider] : 'Unavailable'}</strong></div>
      </div>
      <p>{run.started_at_utc && <>Started {localTime(run.started_at_utc)} · </>}Completed {localTime(run.completed_at_utc)}</p>
      <JsonDetails label="Saved workflow inputs" value={run.weather_aqi_inputs} />
    </section>
    <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">AUDIT TRAIL</p><h2>Decision history</h2></div></div>
      {run.decisions.length ? <ol className="decisions">{run.decisions.map(step => <li key={step.agent}><Badge status={step.status} /><strong>{agentNames[step.agent]}</strong><p>{step.decision}</p><small>{step.started_at_utc} → {step.finished_at_utc} UTC</small></li>)}</ol>
        : <Empty>{run.source === 'bundled' ? 'The bundled snapshot provides final node statuses. Full decision history requires local SQLite replay.' : 'No node decisions were recorded.'}</Empty>}
      {run.errors.map((error, i) => <p key={i} className="notice" role="alert">{agentNames[error.agent]} · {error.reason}</p>)}
    </section>
    {online && <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">REPLAY</p><h2>Saved runs</h2></div></div>{history?.length ? <div className="table-wrap"><table><thead><tr><th>Run</th><th>Forecast issue</th><th>Mode</th><th>Forecast</th></tr></thead>
      <tbody>{history.map(item => item.request_id && <tr key={item.request_id}><td><button className="text-button" onClick={() => select(item.request_id!)}>{item.request_id.slice(0, 8)}</button></td><td>{localTime(item.issue_utc)}</td><td>{item.mode}</td><td><Badge status={item.forecast_status ?? undefined} /></td></tr>)}</tbody></table></div> : <Empty>No saved runs are available.</Empty>}</section>}
    {history?.some(item => item.llm_failure) && <section className="panel">
      <h2>Failed LLM calls</h2>
      {history.filter(item => item.llm_failure).map(item => <p key={item.request_id}>
        {localTime(item.completed_at_utc)} · Groq · {friendly(item.llm_failure)} · {item.llm_latency_ms} ms · Deterministic fallback
      </p>)}
    </section>}
    {calls.length > 0 && <section className="panel" data-enter>
      <h2>LLM call log</h2>
      <div className="table-wrap"><table><thead><tr><th>Called</th><th>Model</th><th>Status</th><th>Latency</th><th>Failure</th></tr></thead>
        <tbody>{calls.map((call, i) => <tr key={i}><td>{localTime(call.called_at_utc)}</td><td>{call.model ?? 'Unavailable'}</td><td><Badge status={call.status ?? undefined} /></td><td className="numeric">{call.latency_ms ?? '—'} ms</td><td>{call.failure ? friendly(call.failure) : 'None'}</td></tr>)}</tbody></table></div>
    </section>}
    <Drift run={run} />
  </>
}

export function Mlops({ run, history, online }: { run: Run; history?: RunSummary[]; online: boolean }) {
  const query = useQuery({ queryKey: ['mlops'], enabled: online, queryFn: ({ signal }) => readApi<MlopsData>('mlops', signal) })
  const data = online ? query.data : undefined
  return <>
    <Heading section="MLOPS MONITOR" title="Data and model operations">Inspect archived lineage, drift evidence and recorded pipeline decisions.</Heading>
    {online && query.isPending && <p className="notice" role="status">Loading local pipeline records…</p>}
    {online && query.isError && <p className="notice">Local MLOps status is unavailable.</p>}
    <div className="panel-grid ops-grid">
      <article className="panel ops-card" data-enter><div className="ops-head"><span className="ops-icon"><Cloud size={19} /></span><p className="eyebrow">HOPSWORKS FEATURE STORE</p></div><h2>Cloud verification</h2><Badge status={data?.cloud_verification ?? 'unverified'} /><p>Connectivity and full feature sync are unverified.</p></article>
      <article className="panel ops-card" data-enter><div className="ops-head"><span className="ops-icon"><Package size={19} /></span><p className="eyebrow">MODEL REGISTRY</p></div><h2>Registry package</h2><p>{data?.local_registry_package ? 'Local metadata package available.' : 'Local package status unavailable.'} Cloud registration unverified.</p></article>
      <article className="panel ops-card" data-enter><div className="ops-head"><span className="ops-icon"><Database size={19} /></span><p className="eyebrow">HISTORICAL DATASET</p></div><h2>Dataset snapshot</h2><p>{data?.dataset_available ? 'Local feature snapshot available.' : 'Forecast lineage is available from the saved run.'}</p>{data?.dataset_start_utc && <p>{localTime(data.dataset_start_utc)} → {localTime(data.dataset_end_utc)}</p>}</article>
      <article className="panel ops-card" data-enter><div className="ops-head"><span className="ops-icon"><RefreshCw size={19} /></span><p className="eyebrow">INGESTION PIPELINE</p></div><h2>Recorded check</h2><p>{friendly(data?.ingestion?.status)}</p>{data?.ingestion && <p>{localTime(data.ingestion.run_at_utc)} · {data.ingestion.row_count} rows · Persistent write {data.ingestion.persistent_write ? 'recorded' : 'unconfirmed'}</p>}</article>
    </div>
    <section className="panel gate-panel" data-enter><div className="panel-head"><div><p className="eyebrow">PROMOTION CONTROL</p><h2>Training gate</h2></div><ShieldCheck size={20} /></div>{data?.training_gate ? <>
      <Badge status={data.training_gate.decision} /><p>Recorded {localTime(data.training_gate.run_at_utc)} · Manual review {data.training_gate.manual_review_requested ? 'requested' : 'unrequested'}</p>
      <div className="gate-stats">
        <div><small>TRAINING</small><strong className="small">{data.training_gate.training_executed ? 'Executed' : 'Not executed'}</strong></div>
        <div><small>CHAMPION CHANGE</small><strong className="small">{data.training_gate.champion_changed ? 'Recorded' : 'None recorded'}</strong></div>
        <div><small>DRIFT STATUS</small><strong className="small">{friendly(data.training_gate.drift_status)}</strong></div>
      </div></> : <Empty>A local training-gate record is required.</Empty>}</section>
    <Drift run={run} />
    {(online || history) && <section className="panel" data-enter><div className="panel-head"><div><p className="eyebrow">HISTORY</p><h2>Drift history</h2></div><Gauge size={20} /></div>{history?.some(item => item.drift_status) ? <div className="table-wrap"><table><thead><tr><th>Run</th><th>Forecast issue</th><th>Mode</th><th>Status</th></tr></thead>
      <tbody>{history.filter(item => item.drift_status).map(item => <tr key={item.request_id}><td>{item.request_id?.slice(0, 8)}</td><td>{localTime(item.issue_utc)}</td><td>{item.mode}</td><td>{friendly(item.drift_status)}</td></tr>)}</tbody></table></div> : <Empty>No recorded drift history.</Empty>}</section>}
    <Provenance run={run} />
  </>
}

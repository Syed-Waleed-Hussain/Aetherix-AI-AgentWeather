import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {
  agentNames, apiBase, archivedEvaluation, friendly, localTime, metricKeys, metrics, modelName, readApi,
  type Cohort, type Evaluation, type Metric, type Mlops as MlopsData, type Run, type RunSummary, type Score,
} from './data'
import { ErrorByHour } from './ErrorByHour'
import type { DriftEvent, LlmCall } from './live'
import { AgentTrace, Badge, Empty, Heading, JsonDetails, Provenance, Section, providerNames } from './ViewParts'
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
    <Section title="What drives a forecast" note="SHAP feature contributions">
      <div className="filters"><label>Explained model<select value={explanations[selected] ? selected : 0} onChange={event => setSelected(Number(event.target.value))}>
        {explanations.map((item, i) => <option value={i} key={item.metric + item.horizon}>{evidenceLabels[item.metric] ?? friendly(item.metric)}, +{item.horizon} h</option>)}
      </select></label></div>
      <ol className="bars">{rows.map(row => <li key={row.name}><span>{row.name}</span><span className="gauge" aria-hidden="true"><i style={{ width: row.mean_absolute_shap / (rows[0].mean_absolute_shap || 1) * 100 + '%' }} /></span><span className="numeric">{row.mean_absolute_shap.toFixed(4)}</span></li>)}</ol>
      <p className="quiet">{shown.method}, {modelName(shown.model)}, {shown.evaluation_rows} held-out hours. A longer bar means a stronger average effect on the output. It does not show the direction. {shown.limitations}</p>
      <JsonDetails label="Explanation provenance" value={{ dataset_sha256: shown.dataset_sha256,
        artifact_sha256: shown.artifact_sha256, feature_schema_sha256: shown.feature_schema_sha256,
        max_additivity_error: shown.max_additivity_error }} />
    </Section>
    <Section title="Exploratory data analysis" note={`${eda.dataset?.row_count.toLocaleString()} hours, ${localTime(eda.dataset?.utc_start)} to ${localTime(eda.dataset?.utc_end)}`}>
      <div className="table-wrap"><table><thead><tr><th>Measure</th><th className="numeric">Hours</th><th className="numeric">Minimum</th><th className="numeric">Maximum</th></tr></thead>
        <tbody>{Object.entries(eda.metric_summary ?? {}).map(([key, row]) => <tr key={key}>
          <td>{evidenceLabels[key] ?? friendly(key)}</td><td className="numeric">{row.count.toLocaleString()}</td>
          <td className="numeric">{'minimum' in row ? row.minimum.toFixed(2) : 'None'}</td>
          <td className="numeric">{'maximum' in row ? row.maximum.toFixed(2) : 'None'}</td>
        </tr>)}</tbody></table></div>
      <p>It rained in {eda.rain_occurrence?.positive_hours.toLocaleString()} of {eda.rain_occurrence?.valid_hours.toLocaleString()} hours, which is why rain is hard to learn here.</p>
      {shownPlot && <><label>EDA plot<select value={shownPlot} onChange={event => setPlot(event.target.value)}>
        {evidence?.plots.map(name => <option key={name} value={name}>{friendly(name)}</option>)}
      </select></label>
        {failedPlot === shownPlot ? <Empty>This plot could not be loaded.</Empty> :
          <img key={shownPlot} className="plot-image" loading="lazy" onError={() => setFailedPlot(shownPlot)} src={apiBase + '/api/model-evidence/plots/' + shownPlot} alt={friendly(shownPlot)} />}
      </>}
      <JsonDetails label="EDA provenance and correlations" value={{ dataset_sha256: eda.dataset_sha256, correlations: eda.core_metric_correlations }} />
    </Section>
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
  return scores.length ? <div className="table-wrap"><table className="score-table"><thead><tr><th>Model</th><th className="numeric">Test hours</th><th className="numeric">MAE, °C</th><th className="numeric">RMSE, °C</th><th className="numeric">R²</th></tr></thead><tbody>
    {scores.map(row => <tr key={row.model}><td>{modelName(row.model)}</td><td className="numeric">{row.n.toLocaleString('en-GB')}</td>{([row.mae, row.rmse, row.r2]).map((value, i) => <td key={i} className={'numeric' + (value !== null && value === [best.mae, best.rmse, best.r2][i] ? ' best' : '')}>{value === null ? 'None' : value.toFixed(3)}</td>)}</tr>)}
  </tbody></table></div> : <Empty>No comparable scores are available for this selection.</Empty>
}

export function Models({ online }: { online: boolean }) {
  const [cohort, setCohort] = useState<Cohort>('LSTM')
  const [hour, setHour] = useState(1)
  const [metric, setMetric] = useState<Metric>('temperature_c')
  const query = useQuery({ queryKey: ['models', cohort, hour, metric], enabled: online,
    queryFn: ({ signal }) => readApi<Evaluation>('models?' + new URLSearchParams({ cohort, horizon: String(hour), metric }), signal) })
  const data = online && query.data ? query.data : archivedEvaluation(cohort, hour)
  const [measure, setMeasure] = useState<'mae' | 'rmse' | 'r2'>('mae')
  const champions = data.champions.filter(row => row.hour === hour)
  return <>
    <Heading title="Model evaluation">How each model family did on hours it had never seen. These are fixed test results from the training history, not a score of today’s forecast.</Heading>
    <section className="block">
      <div className="block-head"><h2>{cohort} matched holdout</h2><div className="block-note">Temperature, test split</div></div>
      <div className="filters">
        <label>Test cohort<select value={cohort} onChange={e => setCohort(e.target.value as Cohort)}><option>LSTM</option><option>SARIMAX</option></select></label>
        <label>Measure<select value={measure} onChange={e => setMeasure(e.target.value as typeof measure)}><option value="mae">MAE</option><option value="rmse">RMSE</option><option value="r2">R²</option></select></label>
        <label>Hours ahead<select value={hour} onChange={e => setHour(Number(e.target.value))}>{Array.from({ length: 24 }, (_, i) => <option key={i} value={i + 1}>+{i + 1} h</option>)}</select></label>
      </div>
      <ErrorByHour cohort={cohort} measure={measure} />
      <h3>Scores {hour} {hour === 1 ? 'hour' : 'hours'} ahead</h3>
      {query.isError && online && <p className="notice">Local evaluation unavailable. Showing bundled results.</p>}
      <ScoreTable scores={data.scores} />
      <p className="quiet">The best value in each column is highlighted. The two cohorts use different hours, so compare models only within one cohort. Gaps in a line mean that family was not chosen for that hour.</p>
    </section>
    <Section title="Known limits">
      <ul className="limits">
        <li><strong>Rain amount.</strong> A day ahead, R² is -0.51, worse than always guessing the average. Karachi has few rainy hours to learn from.</li>
        <li><strong>Very high humidity.</strong> One hour ahead the model caught 146 of 211 test hours at 90% or more. A day ahead it caught none.</li>
        <li><strong>Air quality.</strong> The training data is modeled, so these forecasts cannot be better than that model.</li>
        <li><strong>Beyond a few hours.</strong> Repeating yesterday’s value is often as good as the trained models, and is used where it wins.</li>
      </ul>
    </Section>
    <ModelEvidence online={online} />
    {data.validation_scores.length > 0 && <Section title="Validation scores" note="Used to choose the models"><ScoreTable scores={data.validation_scores} /></Section>}
    {online && <Section title="Chosen models"><div className="filters"><label>Forecast measure<select value={metric} onChange={e => setMetric(e.target.value as Metric)}>{metricKeys.map(key => <option value={key} key={key}>{metrics[key][0]}</option>)}</select></label></div>
      {champions.length ? <div className="table-wrap"><table><thead><tr><th>Ahead</th><th>Model</th><th>Validation measure</th><th className="numeric">Score</th><th>Reason</th></tr></thead>
        <tbody>{champions.map(row => <tr key={row.hour}><td>+{row.hour} h</td><td>{modelName(row.name)}</td><td>{friendly(row.metric)}</td><td className="numeric">{row.score.toFixed(3)}</td><td>{friendly(row.reason)}</td></tr>)}</tbody></table></div>
        : <Empty>No selection record was found for this measure.</Empty>}
    </Section>}
    <p className="hash">Test dataset SHA-256 {data.dataset_sha256 ?? 'unavailable'}</p>
  </>
}

function Drift({ run }: { run: Run }) {
  const drift = run.drift
  const events = (drift.events ?? []) as DriftEvent[]
  const features = drift.feature_flag_count ?? drift.affected_features?.length ?? 0
  const errors = drift.forecast_error_flag_count ?? drift.affected_models?.length ?? 0
  return <Section title="Drift in the latest run" note={<Badge status={drift.status} />}>
    <p>{features} input {features === 1 ? 'feature has' : 'features have'} shifted from the same season in earlier years, and {errors} forecast {errors === 1 ? 'error is' : 'errors are'} above the limit. {drift.recommended_action}</p>
    <p className="quiet">Evaluated {localTime(drift.evaluated_as_of_utc)}. Model review {drift.retraining_review_requested == null ? 'not recorded' : drift.retraining_review_requested ? 'requested' : 'not requested'}.</p>
    {events.length > 0 && <div className="table-wrap"><table><thead><tr><th>Measure</th><th>Type</th><th>Score against limit</th><th className="numeric">Score</th><th className="numeric">Limit</th><th>Action</th></tr></thead>
      <tbody>{events.map(row => <tr key={row.drift_type + row.metric + (row.horizon ?? '')}><td>{evidenceLabels[row.metric] ?? friendly(row.metric)}{row.horizon ? `, +${row.horizon} h` : ''}</td><td>{friendly(row.drift_type)}</td>
        <td><span className="gauge" aria-hidden="true"><i className="warn" style={{ width: Math.min(100, (row.score ?? 0) / row.threshold / 4 * 100) + '%' }} /><b style={{ left: '25%' }} /></span></td>
        <td className="numeric">{row.score?.toFixed(2) ?? 'None'}</td><td className="numeric">{row.threshold}</td><td>{row.action}</td></tr>)}</tbody></table></div>}
    {Boolean(drift.features?.length || drift.forecast_errors?.length) && <JsonDetails label="All measurements and limits" value={{ thresholds: drift.thresholds, features: drift.features, forecast_errors: drift.forecast_errors }} />}
  </Section>
}

export function Operations({ run, history, calls = [], online, select }: { run: Run; history?: RunSummary[]; calls?: LlmCall[]; online: boolean; select: (id: string) => void }) {
  const failed = history?.filter(item => item.llm_failure) ?? []
  return <>
    <Heading title="Agent run log">What each LangGraph agent did in this run, when, and what it decided.</Heading>
    <Section title="Execution trace" note={`${run.predictions.length} predictions, ${run.alerts.length} alert ${run.alerts.length === 1 ? 'window' : 'windows'}`}>
      <AgentTrace run={run} />
      {!run.decisions.length && <p className="quiet">The saved example keeps only the final status of each agent.</p>}
      {run.errors.map((error, i) => <p key={i} className="notice" role="alert">{agentNames[error.agent]} failed: {error.reason}</p>)}
      <dl className="facts"><dt>Started</dt><dd>{localTime(run.started_at_utc ?? run.decisions[0]?.started_at_utc)}</dd><dt>Finished</dt><dd>{localTime(run.completed_at_utc)}</dd><dt>Report</dt><dd>{run.report ? providerNames[run.report.provider] : 'None'}</dd><dt>Run ID</dt><dd>{run.request_id ?? 'Not recorded'}</dd></dl>
      <JsonDetails label="Inputs passed to the agents" value={run.weather_aqi_inputs} />
    </Section>
    {failed.length > 0 && <Section title="Failed LLM calls">
      {failed.map(item => <p key={item.request_id}>{localTime(item.completed_at_utc)}: Groq {friendly(item.llm_failure)} after {item.llm_latency_ms} ms. The fixed template was used.</p>)}
    </Section>}
    {calls.length > 0 && <Section title="Language model calls" note={`${calls.filter(call => call.failure).length} failed of ${calls.length}`}>
      <div className="table-wrap"><table><thead><tr><th>Called</th><th>Model</th><th>Status</th><th className="numeric">Time</th><th>Failure</th></tr></thead>
        <tbody>{calls.map((call, i) => <tr key={i}><td>{localTime(call.called_at_utc)}</td><td>{call.model ?? 'Unavailable'}</td><td><Badge status={call.status ?? undefined} /></td><td className="numeric">{call.latency_ms == null ? 'None' : Math.round(call.latency_ms) + ' ms'}</td><td>{call.failure ? friendly(call.failure) : 'None'}</td></tr>)}</tbody></table></div>
    </Section>}
    {online && <Section title="Saved runs">{history?.length ? <div className="table-wrap"><table><thead><tr><th>Run</th><th>Forecast issue</th><th>Mode</th><th>Forecast</th></tr></thead>
      <tbody>{history.map(item => item.request_id && <tr key={item.request_id}><td><button onClick={() => select(item.request_id!)}>{item.request_id.slice(0, 8)}</button></td><td>{localTime(item.issue_utc)}</td><td>{item.mode}</td><td><Badge status={item.forecast_status ?? undefined} /></td></tr>)}</tbody></table></div> : <Empty>No runs are saved yet. Run a forecast to create one.</Empty>}</Section>}
  </>
}

const cloudRecords: [string, string][] = [
  ['Feature Store, training data', '17,448 feature rows, 18,528 training hours and 17,754 hours of air-pollution history'],
  ['Feature Store, run logs', '4,992 forecasts, 104 agent decisions, 38 language model calls and 286 drift records'],
  ['Model Registry', '10 of 11 model packages registered. The daily retrained set waits for the free upload limit.'],
]

export function Mlops({ run, history, online }: { run: Run; history?: RunSummary[]; online: boolean }) {
  const query = useQuery({ queryKey: ['mlops'], enabled: online, queryFn: ({ signal }) => readApi<MlopsData>('mlops', signal) })
  const data = online ? query.data : undefined
  return <>
    <Heading title="Monitoring">Live checks on the running pipeline: recent runs, drift, and where the records are kept.</Heading>
    {online && query.isError && <p className="notice">Local pipeline records are unavailable.</p>}
    {history && history.length > 0 && <Section title="Recent runs" note={`${history.filter(item => item.forecast_status === 'ok').length} of ${history.length} forecasts completed`}>
      <ol className="runs">{[...history].reverse().map((item, i) => <li key={item.request_id ?? i} className={item.forecast_status !== 'ok' ? 'bad' : item.drift_status === 'forecast_error_increase' ? 'strong' : item.drift_status === 'input_shift' ? 'warn' : 'good'}>
        <span className="visually-hidden">{localTime(item.issue_utc)}: forecast {friendly(item.forecast_status)}, {friendly(item.drift_status)}</span></li>)}</ol>
      <div className="runs-axis"><span>{localTime(history.at(-1)?.issue_utc)}</span><span>{localTime(history[0].issue_utc)}</span></div>
      <ul className="legend"><li><i className="good" />No drift</li><li><i className="warn" />Input shift</li><li><i className="strong" />Forecast error increase</li><li><i className="bad" />Forecast failed</li></ul>
      <details><summary>Runs as a table</summary><div className="table-wrap"><table><thead><tr><th>Forecast issue</th><th>Forecast</th><th>Drift</th></tr></thead>
        <tbody>{history.map((item, i) => <tr key={item.request_id ?? i}><td>{localTime(item.issue_utc)}</td><td>{friendly(item.forecast_status)}</td><td>{friendly(item.drift_status)}</td></tr>)}</tbody></table></div></details>
    </Section>}
    <Drift run={run} />
    <Section title="Hopsworks records" note="Checked 1 January 2027">
      <dl className="facts">{cloudRecords.map(([label, text]) => <div className="fact-pair" key={label}><dt>{label}</dt><dd>{text}</dd></div>)}</dl>
      <p className="quiet">These counts are from a manual read-back. This page does not connect to Hopsworks.</p>
    </Section>
    {data && <Section title="Local pipeline"><dl className="facts">
      <dt>Dataset</dt><dd>{data.dataset_available ? `${localTime(data.dataset_start_utc)} to ${localTime(data.dataset_end_utc)}` : 'Not available'}</dd>
      {data.ingestion && <><dt>Last ingestion check</dt><dd>{friendly(data.ingestion.status)}, {data.ingestion.row_count} rows, {localTime(data.ingestion.run_at_utc)}</dd></>}
      {data.training_gate && <><dt>Training decision</dt><dd>{friendly(data.training_gate.decision)}, {localTime(data.training_gate.run_at_utc)}. Training {data.training_gate.training_executed ? 'ran' : 'did not run'}.</dd></>}
    </dl></Section>}
    <Provenance run={run} />
  </>
}

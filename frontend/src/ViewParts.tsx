import type { ReactNode } from 'react'
import { agentKeys, agentNames, friendly, localTime, type Run } from './data'
import { dataFacts, sourceName, statusLabels } from './live'

export const providerNames = { template: 'Written from a fixed template', template_fallback: 'Written from a fixed template after Groq failed', groq_layout: 'Arranged by Groq from forecast facts', groq_report: 'Written by Groq and checked against the forecast values' }

export function Heading({ title, children }: { title: string; children: ReactNode }) {
  return <header className="view-heading"><h1>{title}</h1><p>{children}</p></header>
}
export function Section({ title, note, children, id }: { title: string; note?: ReactNode; children: ReactNode; id?: string }) {
  return <section className="block" id={id}><div className="block-head"><h2>{title}</h2>{note && <div className="block-note">{note}</div>}</div>{children}</section>
}
export function Empty({ children }: { children: ReactNode }) { return <p className="empty">{children}</p> }

const tones: Record<string, string> = { ok: 'good', high: 'bad', failed: 'bad', error: 'bad', elevated: 'warn', partial: 'warn', degraded: 'warn', input_shift: 'warn', forecast_error_increase: 'warn', stable: 'good' }
export function Badge({ status }: { status?: string }) {
  return <span className={'state ' + (tones[status ?? ''] ?? '')}>{friendly(status)}</span>
}
export function JsonDetails({ label, value }: { label: string; value: unknown }) {
  return <details><summary>{label}</summary><pre tabIndex={0}>{JSON.stringify(value, null, 2)}</pre></details>
}
export function Provenance({ run }: { run: Run }) {
  return <details><summary>Forecast provenance</summary><dl className="facts">
    <dt>Issue time in UTC</dt><dd>{run.issue_utc ?? 'Unavailable'}</dd>
    <dt>Loaded from</dt><dd>{run.source === 'sqlite' ? 'Saved local run' : run.source === 'feed' ? 'Public forecast feed' : 'Bundled historical snapshot'}</dd>
    <dt>Input mode</dt><dd>{friendly(run.model_provenance.mode)}</dd>
    <dt>Dataset SHA-256</dt><dd>{run.model_provenance.dataset_sha256 ?? 'Unavailable'}</dd>
    <dt>Model selection</dt><dd>{friendly(run.model_provenance.selection_source)}</dd>
    {Object.entries(run.model_provenance.sources).map(([key, value]) => <div className="fact-pair" key={key}><dt>{friendly(key)}</dt><dd>{sourceName(value)}</dd></div>)}
  </dl></details>
}

export function Freshness({ run }: { run: Run }) {
  const fresh = ['current', 'modeled_inputs'].includes(run.data_status)
  return <p className={'freshness ' + (fresh ? 'good' : 'warn')}><strong>{statusLabels[run.data_status]}</strong> Issued {localTime(run.issue_utc)}</p>
}
export function DataStatus({ run }: { run: Run }) {
  return <section className="data-status" aria-label="Data freshness and provenance">
    <dl>{dataFacts(run).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    {run.data_status === 'stale_current' && <p className="notice">This forecast is more than 2 hours old. A newer one should replace it after the next hourly run.</p>}
    {['archived_current', 'historical'].includes(run.data_status) && <p className="notice">This is a past forecast. It does not describe the weather now.</p>}
  </section>
}

/** The four agents on one time axis, drawn from their recorded start and finish times. */
export function AgentTrace({ run }: { run: Run }) {
  const steps = agentKeys.map(agent => ({ agent, step: run.decisions.find(row => row.agent === agent) }))
  const starts = run.decisions.map(row => Date.parse(row.started_at_utc))
  const first = Math.min(...starts)
  const total = Math.max(1, Math.max(...run.decisions.map(row => Date.parse(row.finished_at_utc))) - first)
  return <ol className="trace">{steps.map(({ agent, step }) => {
    const from = step ? Date.parse(step.started_at_utc) - first : 0
    const took = step ? Date.parse(step.finished_at_utc) - first - from : 0
    return <li key={agent}>
      <strong>{agentNames[agent]}</strong>
      <Badge status={run.statuses[agent]} />
      {step ? <>
        <span className="lane" aria-hidden="true"><i style={{ left: from / total * 100 + '%', width: `max(3px, ${took / total * 100}%)` }} /></span>
        <span className="took">{took < 1000 ? Math.round(took) + ' ms' : (took / 1000).toFixed(2) + ' s'}</span>
        <p>{step.decision === 'groq_report' ? providerNames.groq_report : friendly(step.decision)}</p>
      </> : <p>Timing was not saved for this run.</p>}
    </li>
  })}</ol>
}

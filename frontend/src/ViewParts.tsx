import type { ReactNode } from 'react'
import { Workflow } from 'lucide-react'
import { agentKeys, agentNames, friendly, type Run } from './data'
import { dataFacts } from './live'

export const providerNames = { template: 'Deterministic template', template_fallback: 'Deterministic fallback', groq_layout: 'Groq layout with forecast-sourced facts', groq_report: 'Groq narrative checked against forecast facts' }

export function Heading({ section, title, children }: { section: string; title: string; children: ReactNode }) {
  return <header className="view-heading" data-enter>
    <p className="eyebrow"><span className="eyebrow-rule" aria-hidden="true" />{section}</p>
    <h1>{title}</h1>
    <p>{children}</p>
  </header>
}
export function Empty({ children }: { children: ReactNode }) { return <p className="empty">{children}</p> }
export function Badge({ status }: { status?: string }) {
  return <span className={'chip state ' + ({ ok: 'good', high: 'danger', failed: 'danger', elevated: 'amber-chip', partial: 'amber-chip', degraded: 'amber-chip' }[status ?? ''] ?? '')}><i className="chip-dot" aria-hidden="true" />{friendly(status)}</span>
}
export function JsonDetails({ label, value }: { label: string; value: unknown }) {
  return <details className="detail-block"><summary>{label}</summary><pre>{JSON.stringify(value, null, 2)}</pre></details>
}
export function Provenance({ run }: { run: Run }) {
  return <details className="detail-block"><summary>Forecast provenance</summary><dl className="facts">
    <dt>Issue time · UTC</dt><dd>{run.issue_utc ?? 'Unavailable'}</dd>
    <dt>Data source</dt><dd>{run.source === 'sqlite' ? 'Saved SQLite run' : run.source === 'feed' ? 'Public pipeline feed' : 'Bundled historical snapshot'}</dd>
    <dt>Input mode</dt><dd>{friendly(run.model_provenance.mode)}</dd>
    <dt>Dataset SHA-256</dt><dd>{run.model_provenance.dataset_sha256 ?? 'Unavailable'}</dd>
    <dt>Selection source</dt><dd>{friendly(run.model_provenance.selection_source)}</dd>
    {Object.entries(run.model_provenance.sources).map(([key, value]) => <div className="fact-pair" key={key}><dt>{friendly(key)}</dt><dd>{value}</dd></div>)}
  </dl></details>
}

export function DataStatus({ run, attribution = [] }: { run: Run; attribution?: string[] }) {
  return <section className="data-status" aria-label="Data freshness and provenance">
    <dl>{dataFacts(run).map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    {attribution.length > 0 && <small>{attribution.join(' · ')}</small>}
  </section>
}

export function AgentFlow({ run }: { run: Run }) {
  return <ol className="agent-flow">{agentKeys.map((agent, index) => <li key={agent}>
    <span className="flow-index" aria-hidden="true">{String(index + 1).padStart(2, '0')}</span>
    <span className="flow-icon" aria-hidden="true"><Workflow size={17} /></span>
    <strong>{agentNames[agent]}</strong>
    <Badge status={run.statuses[agent]} />
  </li>)}</ol>
}

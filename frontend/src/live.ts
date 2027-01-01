import { useQuery } from '@tanstack/react-query'
import { friendly, localTime, metricKeys, metrics, type Metric, type Run, type RunSummary } from './data'

const DEFAULT_FEED = 'https://raw.githubusercontent.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather/live-data/latest.json'
export const feedUrl = import.meta.env.VITE_FEED_URL?.trim() || DEFAULT_FEED
const HOUR = 3_600_000

export type LlmCall = { called_at_utc?: string | null; model?: string | null; status?: string | null; failure?: string | null; latency_ms?: number | null }
export type DriftEvent = { time_utc: string; metric: string; drift_type: string; score: number | null; threshold: number; action: string; horizon?: number }
export type Feed = {
  schema_version: 1; published_at_utc: string; latest_data_utc: string; attribution: string[]
  run: Run; history: RunSummary[]; llm_calls: LlmCall[]; drift_events: DriftEvent[]
}

export function issueStatus(run: Run, now = Date.now()): Run['data_status'] {
  if (run.mode !== 'current') return run.data_status
  const age = now - Date.parse(run.issue_utc ?? '')
  if (!(age >= 0 && age < 24 * HOUR)) return 'archived_current'
  if (age >= 2 * HOUR) return 'stale_current'
  return run.model_provenance.mode === 'current_modeled_inputs' ? 'modeled_inputs' : 'current'
}

/** Accept one complete forecast whose valid times match its own issue time. */
export function parseFeed(value: unknown, now = Date.now()): Feed {
  const feed = value as Feed
  const issue = Date.parse(feed?.run?.issue_utc ?? '')
  const published = Date.parse(feed?.published_at_utc)
  const observed = Date.parse(feed?.latest_data_utc)
  const rows = feed?.run?.predictions
  const lists = [rows, feed?.run?.alerts, feed?.run?.decisions, feed?.run?.errors, feed?.history, feed?.llm_calls, feed?.drift_events, feed?.attribution]
  const valid = feed?.schema_version === 1 && feed.run?.mode === 'current' && issue % HOUR === 0
    && observed <= published && published <= now + 300_000 && issue <= published && published <= issue + 2 * HOUR
    && lists.every(Array.isArray) && rows.length === 192
    && rows.every(row => metricKeys.includes(row.metric) && Number.isFinite(row.value) && Date.parse(row.valid_at_utc) === issue + row.horizon * HOUR)
    && new Set(rows.map(row => row.metric + row.horizon)).size === 192
    && Boolean(feed.run.model_provenance?.sources && feed.run.weather_aqi_inputs && feed.run.statuses && feed.run.drift)
  if (!valid) throw new Error('The public forecast feed is invalid.')
  return { ...feed, run: { ...feed.run, source: 'feed', inference_enabled: false, data_status: issueStatus(feed.run, now) } }
}

export function useFeed(enabled = true) {
  return useQuery({
    queryKey: ['public-feed'], enabled: enabled && /^(https:\/\/|\/(?!\/))/.test(feedUrl),
    staleTime: 5 * 60_000, refetchInterval: 5 * 60_000,
    queryFn: async ({ signal }) => {
      const response = await fetch(feedUrl, { signal: AbortSignal.any([signal, AbortSignal.timeout(6000)]), credentials: 'omit' })
      if (!response.ok) throw new Error('The public forecast feed is unavailable.')
      return parseFeed(await response.json())
    },
  })
}

export const statusLabels: Record<Run['data_status'], string> = {
  historical: 'Historical', synthetic: 'Synthetic', unavailable: 'Unavailable', current: 'Live',
  modeled_inputs: 'Live', stale_current: 'Stale', archived_current: 'Archived',
}

const sourceNames: Record<string, string> = { openweather: 'OpenWeather', open_meteo_modeled: 'Open-Meteo model estimate' }
export function sourceName(value?: string) { return value ? sourceNames[value] ?? friendly(value) : 'Saved input' }

export function dataFacts(run: Run): [string, string][] {
  const sources = run.model_provenance.sources
  const modeled = Object.entries(sources).filter(([, value]) => /modeled|reanalysis/.test(value))
    .map(([key]) => key === 'pm2_5_ug_m3' ? 'PM2.5' : metrics[key as Metric]?.[0] ?? friendly(key))
  const stamps = Object.values(run.model_provenance.field_lineage ?? {}).map(row => row.source_timestamp).filter(Boolean)
  const latest = stamps.sort((a, b) => Date.parse(a) - Date.parse(b)).at(-1) ?? run.issue_utc
  const current = run.mode === 'current'
  const freshness = !current ? 'Expired, fixed archive' : run.data_status === 'stale_current' ? 'Stale, over 2 hours old'
    : run.data_status === 'archived_current' ? 'Expired, over 24 hours old' : 'Fresh, under 2 hours old'
  return [
    ['Forecast generated', localTime(run.completed_at_utc)],
    ['Latest input data', localTime(latest)],
    ['Input sources', [...new Set(Object.values(sources))].map(sourceName).join(', ') || 'Unavailable'],
    ['Freshness', freshness],
    ['Modeled inputs', modeled.join(', ') || 'None'],
    ['Data mode', run.mode === 'synthetic' ? 'Synthetic demonstration' : !current ? 'Historical demonstration'
      : run.data_status === 'archived_current' ? 'Archived pipeline forecast' : run.source === 'feed' ? 'Live pipeline forecast' : 'Local pipeline forecast'],
  ]
}

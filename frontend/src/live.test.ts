import { describe, expect, it } from 'vitest'
import { archivedRun, metricKeys, type Run } from './data'
import { dataFacts, issueStatus, parseFeed } from './live'

const HOUR = 3_600_000
const issue = Date.UTC(2026, 11, 31, 11)
const at = (hours: number) => new Date(issue + hours * HOUR).toISOString()

function fixture() {
  const template = archivedRun.predictions[0]
  const run = {
    ...structuredClone(archivedRun), mode: 'current', issue_utc: at(0), completed_at_utc: at(0.2),
    model_provenance: { mode: 'current_modeled_inputs', sources: { temperature_c: 'openweather', us_aqi: 'open_meteo_modeled' },
      field_lineage: { temperature_c: { source_timestamp: at(0.1) } } },
    predictions: metricKeys.flatMap(metric => Array.from({ length: 24 }, (_, i) => ({ ...template, metric, horizon: i + 1, valid_at_utc: at(i + 1), value: 1 }))),
  } as unknown as Run
  return { schema_version: 1, published_at_utc: at(0.3), latest_data_utc: at(0.1), attribution: ['Fixture'], run, history: [], llm_calls: [], drift_events: [] }
}

describe('public feed', () => {
  it('accepts a complete feed and derives freshness from its issue time', () => {
    const labels = (hours: number) => parseFeed(fixture(), issue + hours * HOUR).run.data_status
    expect(labels(1)).toBe('modeled_inputs')
    expect(labels(3)).toBe('stale_current')
    expect(labels(25)).toBe('archived_current')
    expect(issueStatus(archivedRun, issue)).toBe('historical')
  })

  it('rejects incomplete, relabelled, future or malformed feeds', () => {
    const bad: ((feed: ReturnType<typeof fixture>) => void)[] = [
      feed => { feed.run.predictions.pop() },
      feed => { feed.run.issue_utc = at(1) },
      feed => { feed.published_at_utc = at(9) },
      feed => { feed.run.predictions[0].value = NaN },
      feed => { feed.schema_version = 2 },
      feed => { feed.run.mode = 'synthetic' as Run['mode'] },
    ]
    for (const change of bad) {
      const feed = fixture()
      change(feed)
      expect(() => parseFeed(feed, issue + HOUR)).toThrow()
    }
    for (const value of [null, {}, [], 'text']) expect(() => parseFeed(value)).toThrow()
  })

  it('labels modeled inputs, live data and the historical archive', () => {
    const live = Object.fromEntries(dataFacts(parseFeed(fixture(), issue + HOUR).run))
    expect(live['Modeled inputs']).toBe('Air quality')
    expect(live['Data mode']).toBe('Live pipeline forecast')
    expect(live.Freshness).toContain('Fresh')
    const old = Object.fromEntries(dataFacts(archivedRun))
    expect(old['Data mode']).toBe('Historical demonstration')
    expect(old.Freshness).toContain('Expired')
  })
})

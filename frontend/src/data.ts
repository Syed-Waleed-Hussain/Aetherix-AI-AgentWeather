import snapshot from 'virtual:aetherix-snapshot'

export const metrics = {
  temperature_c: ['Temperature', '°C', 1],
  relative_humidity_percent: ['Humidity', '%', 1],
  wind_speed_kmh: ['Wind speed', 'km/h', 1],
  wind_direction_degrees: ['Wind direction', '°', 0],
  precipitation_mm: ['Precipitation', 'mm', 2],
  rain_occurred: ['Rain probability', '%', 1],
  uv_index: ['UV index', 'UV index', 1],
  us_aqi: ['Air quality', 'US AQI', 0],
} as const
export type Metric = keyof typeof metrics
export type Cohort = 'LSTM' | 'SARIMAX'
export type Audience = 'general' | 'outdoor_workers' | 'sensitive_groups'
export const audiences: Record<Audience, string> = {
  general: 'General public', outdoor_workers: 'Outdoor workers', sensitive_groups: 'Children and sensitive groups',
}
/** Alert Agent thresholds from aetherix_weather/agent_reporting.py: [elevated, high] in stored units. */
export const ALERT_LEVELS: Partial<Record<Metric, [number, number]>> = {
  temperature_c: [38, 42], relative_humidity_percent: [90, 97], wind_speed_kmh: [40, 60],
  precipitation_mm: [7.5, 15], rain_occurred: [.85, .95], uv_index: [6, 8], us_aqi: [101, 151],
}
/** US EPA category for an AQI value. */
export function aqiBand(value: number): [string, string] {
  return value <= 50 ? ['Good', '#4fa37a'] : value <= 100 ? ['Moderate', '#d9b44a'] : value <= 150 ? ['Unhealthy for sensitive groups', '#dd8a3e']
    : value <= 200 ? ['Unhealthy', '#dc6552'] : value <= 300 ? ['Very unhealthy', '#a56fc4'] : ['Hazardous', '#a3445a']
}
const precautions: Record<string, [string, string, string]> = {
  high_aqi: ['Reduce prolonged strenuous outdoor activity.', 'Move strenuous tasks indoors where practical and plan indoor breaks.', 'Choose lighter outdoor activities or spend more time indoors.'],
  extreme_heat: ['Drink water and spend time in shade or a cooler place.', 'Schedule strenuous tasks for cooler hours and take water and shade breaks.', 'Avoid long sessions in direct sun and take cooling breaks.'],
  heavy_rain: ['Use another route if you encounter a flooded road.', 'Pause work in exposed or flood-prone locations.', 'Stay away from floodwater, storm drains, and fast-flowing water.'],
  strong_wind: ['Stay clear of trees, loose objects, and power lines.', 'Secure loose materials and review outdoor work conditions before continuing.', 'Move activities away from trees and unsecured structures.'],
  high_uv: ['Seek shade and use protective clothing and sunscreen.', 'Use shade during breaks and wear protective clothing.', 'Plan shaded activities and use sun protection.'],
}
export const agentNames = {
  forecast: 'Forecast Agent', alert: 'Alert Agent', weather_report: 'Weather Report Agent', drift_detection: 'Drift Detection Agent',
} as const
export type Agent = keyof typeof agentNames
export const agentKeys = Object.keys(agentNames) as Agent[]
export const metricKeys = Object.keys(metrics) as Metric[]
export type ModelRef = { name: string; artifact?: string | null; dataset_sha256?: string | null; feature_schema_sha256?: string | null; selection?: string | null; fallback_for?: string | null }
export type Prediction = { metric: Metric; horizon: number; valid_at_utc: string; value: number; unit: string; model: ModelRef; physical_bounds_applied?: boolean }
export type Alert = {
  type: string; metric: Metric; severity: 'high' | 'elevated'; start_utc: string; end_utc_exclusive: string
  threshold: number; peak: number; unit: string; explanation: string; audience: Audience
  precaution: string; precautions?: Partial<Record<Audience, string>>; models: ModelRef[]
}
export type Score = { model: string; n: number; mae: number | null; rmse: number | null; r2: number | null }
export type RunSummary = { request_id?: string | null; mode: 'local' | 'current' | 'synthetic'; issue_utc?: string | null; completed_at_utc?: string | null; forecast_status?: string | null; drift_status?: string | null; llm_failure?: string | null; llm_latency_ms?: number | null }
export type Run = RunSummary & {
  city: string; horizon: number; source: 'sqlite' | 'bundled' | 'feed'; data_status: 'historical' | 'synthetic' | 'unavailable' | 'current' | 'modeled_inputs' | 'stale_current' | 'archived_current'
  inference_enabled: boolean; started_at_utc?: string | null
  weather_aqi_inputs: Partial<Record<Metric, number | null>>
  model_provenance: { dataset_sha256?: string | null; mode?: string | null; selection_source?: string | null; sources: Record<string, string>; field_lineage?: Record<string, { source_timestamp: string }>; provider_failures?: Record<string, string> }
  predictions: Prediction[]; coverage_gaps: object[]; forecast_fallbacks: object[]
  alerts: Alert[]; report: { text: string; provider: 'template' | 'template_fallback' | 'groq_layout' | 'groq_report'; alert_count: number } | null
  statuses: Partial<Record<Agent, string>>
  drift: { status?: string; evaluated_as_of_utc?: string; feature_flag_count?: number; forecast_error_flag_count?: number; recommended_action?: string; affected_features?: string[]; affected_models?: object[]; features?: object[]; forecast_errors?: object[]; thresholds?: Record<string, number>; events?: object[]; retraining_review_requested?: boolean }
  decisions: { agent: Agent; status: string; decision: string; started_at_utc: string; finished_at_utc: string }[]
  errors: { agent: Agent; reason: string }[]
}
export type Evaluation = {
  cohort: Cohort; horizon: number; split: 'test'; metric: 'temperature_c'; scores: Score[]
  source: 'local_artifacts' | 'bundled'; dataset_sha256?: string | null
  validation_dataset_sha256?: string | null; champion_dataset_sha256?: string | null
  champions: { hour: number; name: string; metric: string; score: number; reason: string }[]
  validation_scores: Score[]
}
export type Mlops = {
  cloud_verification: 'unverified'; dataset_available: boolean; dataset_sha256?: string
  dataset_start_utc?: string; dataset_end_utc?: string; local_registry_package: boolean
  ingestion?: { status: string; run_at_utc: string; persistent_write: boolean; row_count: number }
  training_gate?: { decision: string; run_at_utc: string; drift_status: string; manual_review_requested: boolean; training_executed: boolean; champion_changed: boolean }
}

const { evaluation, ...rawSnapshot } = snapshot as Pick<Run, 'city' | 'horizon' | 'mode'
  | 'weather_aqi_inputs' | 'model_provenance' | 'predictions' | 'coverage_gaps'
  | 'alerts' | 'report' | 'statuses' | 'drift' | 'issue_utc' | 'completed_at_utc'>
  & { evaluation: Record<Cohort, Record<string, Score[]>> }
export const archivedRun: Run = {
  ...rawSnapshot,
  source: 'bundled', inference_enabled: false, decisions: [], errors: [], forecast_fallbacks: [], data_status: 'historical',
}
export function archivedEvaluation(cohort: Cohort, horizon: number): Evaluation {
  const table: Record<string, Score[]> = evaluation[cohort]
  return { cohort, horizon, split: 'test', metric: 'temperature_c', scores: table[String(horizon)] ?? [],
    source: 'bundled', champions: [], validation_scores: [], dataset_sha256: archivedRun.model_provenance.dataset_sha256 }
}

export function precaution(alert: Alert, audience: Audience) {
  const index = (Object.keys(audiences) as Audience[]).indexOf(audience)
  return alert.precautions?.[audience] ?? (audience === alert.audience ? alert.precaution : precautions[alert.type]?.[index]) ?? 'Precaution unavailable for this audience.'
}

const localFormatter = new Intl.DateTimeFormat('en-GB', {
  day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  hourCycle: 'h23', timeZone: 'Asia/Karachi',
})
const hours = new Intl.DateTimeFormat('en-GB', { hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'Asia/Karachi' })
export function localTime(value?: string | null, short = false): string {
  if (!value || !Number.isFinite(Date.parse(value))) return 'Unavailable'
  return short ? hours.format(new Date(value)) : localFormatter.format(new Date(value)) + ' PKT'
}
export function displayValue(metric: Metric, value: number) { return metric === 'rain_occurred' ? value * 100 : value }
export function series(run: Run, metric: Metric, horizon = run.horizon) {
  return run.predictions.filter(row => row.metric === metric && row.horizon <= horizon && Number.isFinite(row.value))
    .sort((a, b) => a.horizon - b.horizon)
}
export function number(metric: Metric, value?: number | null) {
  return value == null || !Number.isFinite(value) ? '—' : displayValue(metric, value).toFixed(metrics[metric][2])
}
export function friendly(value?: string | null) {
  return value ? value.replaceAll('_', ' ') : 'Unavailable'
}
export function modelName(value: string) {
  if (value.startsWith('ridge_alpha_')) return 'Ridge regression (α ' + value.replace('ridge_alpha_', '') + ')'
  if (value.includes('sarimax')) return 'SARIMAX'
  if (value.includes('lstm')) return 'LSTM'
  if (value === 'random_forest') return 'Random forest'
  if (value === 'seasonal_naive') return 'Seasonal baseline'
  const label = friendly(value)
  return label[0].toUpperCase() + label.slice(1)
}

export const apiBase = import.meta.env.VITE_API_URL?.trim().replace(/\/$/, '') || ''
export async function readApi<T>(path: string, signal?: AbortSignal): Promise<T> {
  return callApi<T>(path, { signal })
}
export async function readWorkspace(signal: AbortSignal): Promise<Run> {
  const value = await readApi<Run>('workspace', signal)
  if (!value || !['historical', 'synthetic', 'unavailable', 'current', 'modeled_inputs', 'stale_current', 'archived_current'].includes(value.data_status) ||
      !['sqlite', 'bundled'].includes(value.source) || !Number.isInteger(value.horizon) ||
      !Array.isArray(value.predictions) || !Array.isArray(value.alerts) ||
      !value.weather_aqi_inputs || !value.model_provenance?.sources || !value.statuses || !value.drift) {
    throw new Error('Local API returned an invalid workspace.')
  }
  return value
}
export async function callApi<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(apiBase + '/api/' + path, { ...options, redirect: 'error', cache: 'no-store' })
  if (!response.ok) {
    const problem = await response.json().catch(() => null)
    throw new Error(typeof problem?.detail === 'string' ? problem.detail : 'Local API unavailable (' + response.status + ').')
  }
  return response.json()
}

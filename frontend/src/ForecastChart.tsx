import LineChart from './LineChart'
import { ALERT_LEVELS, displayValue, localTime, metrics, modelName, type Metric, type Prediction } from './data'
import { skyColor, sunElevation } from './sky'

const HOUR = 3_600_000

export default function ForecastChart({ metric, rows, horizon, issue, input }: {
  metric: Metric; rows: Prediction[]; horizon: number; issue?: string | null; input?: number | null
}) {
  const [name, unit, digits] = metrics[metric]
  const byHour = new Map(rows.map(row => [row.horizon, row]))
  const start = Date.parse(issue ?? '')
  const origin = input != null && Number.isFinite(start)
  const hours = Array.from({ length: horizon }, (_, i) => byHour.get(i + 1))
  const times = hours.map((row, i) => row?.valid_at_utc ?? (Number.isFinite(start) ? new Date(start + (i + 1) * HOUR).toISOString() : ''))
  const values = hours.map(row => row ? displayValue(metric, row.value) : null)
  const peak = Math.max(0, ...values.map(value => value ?? 0))
  const level = ALERT_LEVELS[metric]
  const direction = metric === 'wind_direction_degrees'
  const zero = ['precipitation_mm', 'rain_occurred', 'uv_index'].includes(metric) || direction
  return <LineChart label={name + ' forecast chart'} unit={unit} digits={digits} kind={direction ? 'dot' : metric === 'precipitation_mm' ? 'bar' : 'line'}
    lines={[{ name, color: 'var(--data)', values: origin ? [displayValue(metric, input), ...values] : values }]}
    ticks={(origin ? [issue!, ...times] : times).map(time => localTime(time, true))}
    titles={[...(origin ? ['Input at issue, ' + localTime(issue)] : []), ...times.map(time => localTime(time))]}
    notes={[...(origin ? ['Model input, not a forecast'] : []), ...hours.map(row => row ? 'Forecast by ' + modelName(row.model.name) : 'Missing forecast')]}
    origin={origin} min={zero ? 0 : undefined}
    max={direction ? 360 : metric === 'rain_occurred' ? Math.min(100, Math.max(10, Math.ceil(peak / 10) * 10)) : metric === 'precipitation_mm' ? Math.max(1, Math.ceil(peak)) : undefined}
    yTicks={direction ? [[0, 'N'], [90, 'E'], [180, 'S'], [270, 'W'], [360, 'N']] : undefined}
    level={level ? { value: displayValue(metric, level[0]), name: 'Alert level ' + level[0] } : undefined}
    sky={Number.isFinite(start) ? Array.from({ length: 72 }, (_, i) => skyColor(sunElevation(start + (origin ? 0 : HOUR) + i / 71 * (horizon - (origin ? 0 : 1)) * HOUR))) : undefined} />
}

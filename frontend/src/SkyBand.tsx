import { useId, useMemo, useState, type PointerEvent } from 'react'
import { aqiBand, localTime, number, series, type Run } from './data'
import { skyColor, sunElevation, sunEvents } from './sky'
import { useWidth } from './useWidth'

const HOUR = 3_600_000

/** The next forecast hour for a current run, or midday for an archived one. */
export function usePickedHour(run: Run) {
  const temp = useMemo(() => series(run, 'temperature_c'), [run])
  const [picked, setPicked] = useState<number>()
  const next = temp.findIndex(row => Date.parse(row.valid_at_utc) >= Date.now())
  const index = Math.min(picked ?? (run.mode === 'current' && next >= 0 ? next : 15), Math.max(0, temp.length - 1))
  return { temp, index, point: temp[index], setPicked }
}

/** Twenty-four hours of Karachi sky. The forecast temperature is the horizon line. */
export default function SkyBand({ run, index, onPick, height, top = 0.3, bottom = 0.78, detail = false }: {
  run: Run; index: number; onPick: (index: number) => void; height: number; top?: number; bottom?: number; detail?: boolean
}) {
  const [host, width] = useWidth<HTMLDivElement>(1200)
  const id = useId().replace(/\W/g, '')
  const temp = useMemo(() => series(run, 'temperature_c'), [run])
  const start = Date.parse(temp[0]?.valid_at_utc ?? '')
  const end = Date.parse(temp.at(-1)?.valid_at_utc ?? '')
  const span = Math.max(HOUR, end - start)
  const pad = width < 600 ? 22 : 36
  const x = (time: number) => pad + (time - start) / span * (width - 2 * pad)
  const values = temp.map(row => row.value)
  const low = Math.min(...values)
  const high = Math.max(...values)
  const y = (value: number) => height * bottom - (value - low) / (high - low || 1) * height * (bottom - top)
  const margin = span * pad / (width - 2 * pad)
  const stops = useMemo(() => Array.from({ length: 121 }, (_, i) => skyColor(sunElevation(start - margin + (span + 2 * margin) * i / 120))), [start, span, margin])
  const suns = useMemo(() => sunEvents(start, end), [start, end])
  if (!temp.length) return <p className="empty">Temperature coverage is unavailable for this run.</p>

  const points = temp.map(row => [x(Date.parse(row.valid_at_utc)), y(row.value)] as const)
  const line = points.map(([px, py], i) => `${i ? 'L' : 'M'}${px.toFixed(1)},${py.toFixed(1)}`).join('')
  const ground = `M0,${points[0][1]}L${line.slice(1)}L${width},${points.at(-1)![1]}V${height}H0Z`
  const [px, py] = points[index]
  const step = width < 600 ? 6 : 3
  const rain = series(run, 'rain_occurred')
  const wind = series(run, 'wind_speed_kmh')
  const direction = series(run, 'wind_direction_degrees')
  const aqi = series(run, 'us_aqi')
  const rows = detail ? 186 : 0
  const cell = (width - 2 * pad) / Math.max(1, temp.length - 1)

  function scrub(event: PointerEvent<HTMLDivElement>) {
    if (event.type === 'pointermove' && event.pointerType !== 'mouse' && !event.buttons) return
    const box = event.currentTarget.getBoundingClientRect()
    const hour = Math.round((event.clientX - box.left - pad) / (width - 2 * pad) * (temp.length - 1))
    onPick(Math.min(temp.length - 1, Math.max(0, hour)))
  }

  return <div className="skyband" ref={host} style={{ height: height + rows }} onPointerMove={scrub} onPointerDown={scrub}>
    <svg width={width} height={height + rows} aria-hidden="true">
      <defs><linearGradient id={id} gradientUnits="userSpaceOnUse" x1={0} x2={width}>
        {stops.map((color, i) => <stop key={i} offset={i / 120} stopColor={color} />)}
      </linearGradient></defs>
      <rect width={width} height={height} fill={`url(#${id})`} />
      <path className="ground" d={ground} />
      {suns.map(event => <g key={event.time} className="sun-mark">
        <line x1={x(event.time)} x2={x(event.time)} y1={height - 46} y2={height - 34} />
        <text x={x(event.time)} y={height - 51} textAnchor="middle">{event.kind} {localTime(new Date(event.time).toISOString(), true)}</text>
      </g>)}
      <path className="horizon" d={line} pathLength={1} />
      <line className="picked-line" x1={px} x2={px} y1={py} y2={height + rows} />
      {temp.map((row, i) => i % step === 0 && <text key={row.horizon} className="hour" x={points[i][0]} y={height - 14} textAnchor="middle">{localTime(row.valid_at_utc, true)}</text>)}
      {detail && <g transform={`translate(0 ${height})`}>
        <text className="row-name" x={pad} y={20}>Chance of rain, %</text>
        {rain.map((row, i) => <rect key={i} className="rain" x={points[i][0] - cell * .32} width={cell * .64} y={58 - Math.max(1.5, row.value * 30)} height={Math.max(1.5, row.value * 30)} />)}
        <text className="row-name" x={pad} y={82}>Wind, km/h</text>
        {wind.map((row, i) => <g key={i} transform={`translate(${points[i][0]} 100)`}>
          {(width >= 600 || i % 2 === 0) && <path className="barb" transform={`rotate(${(direction[i]?.value ?? 0) + 180})`} d="M0,6V-6M-3.2,-2.4L0,-6L3.2,-2.4" />}
          {i % step === 0 && <text className="cell" y={22} textAnchor="middle">{row.value.toFixed(0)}</text>}
        </g>)}
        <text className="row-name" x={pad} y={146}>Air quality, US AQI</text>
        {aqi.map((row, i) => <g key={i}>
          <rect x={points[i][0] - cell / 2 + 1} width={Math.max(1, cell - 2)} y={154} height={5} fill={aqiBand(row.value)[1]} />
          {i % step === 0 && <text className="cell" x={points[i][0]} y={176} textAnchor="middle">{row.value.toFixed(0)}</text>}
        </g>)}
      </g>}
      <g className="picked">
        <circle cx={px} cy={py} r={6} />
        <text x={Math.min(width - 34, Math.max(34, px))} y={py - 18} textAnchor="middle">{number('temperature_c', temp[index].value)}°</text>
      </g>
    </svg>
    <input type="range" min={0} max={temp.length - 1} value={index} aria-label="Forecast hour"
      aria-valuetext={`${localTime(temp[index].valid_at_utc)}, ${number('temperature_c', temp[index].value)} °C`}
      onChange={event => onPick(Number(event.target.value))} />
  </div>
}

const compass = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']
/** Every forecast value for the chosen hour. */
export function HourReadout({ run, index }: { run: Run; index: number }) {
  const at = (metric: Parameters<typeof series>[1]) => series(run, metric)[index]?.value
  const direction = at('wind_direction_degrees')
  const quality = at('us_aqi')
  const cells: [string, string, string, string?][] = [
    ['Humidity', number('relative_humidity_percent', at('relative_humidity_percent')), '%'],
    ['Wind', number('wind_speed_kmh', at('wind_speed_kmh')), 'km/h', direction == null ? undefined : 'from ' + compass[Math.round(direction / 45) % 8]],
    ['Chance of rain', number('rain_occurred', at('rain_occurred')), '%', number('precipitation_mm', at('precipitation_mm')) + ' mm'],
    ['UV index', number('uv_index', at('uv_index')), ''],
    ['Air quality', number('us_aqi', quality), 'US AQI', quality == null ? undefined : aqiBand(quality)[0]],
  ]
  return <dl className="readout">{cells.map(([label, value, unit, note]) => <div key={label}>
    <dt>{label}</dt>
    <dd><strong>{value}</strong> {unit}{note && <span>{label === 'Wind' && direction != null &&
      <svg className="vane" viewBox="-8 -8 16 16" aria-hidden="true" style={{ transform: `rotate(${direction + 180}deg)` }}><path d="M0,6V-6M-3.5,-2.5L0,-6L3.5,-2.5" /></svg>}{note}</span>}</dd>
  </div>)}</dl>
}

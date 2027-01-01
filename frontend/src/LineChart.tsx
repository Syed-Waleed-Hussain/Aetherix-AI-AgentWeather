import { useState, type KeyboardEvent, type PointerEvent } from 'react'
import { useWidth } from './useWidth'

export type Line = { name: string; color: string; values: (number | null)[] }
type Props = {
  label: string; lines: Line[]; ticks: string[]; titles?: string[]; unit: string; digits?: number
  min?: number; max?: number; kind?: 'line' | 'bar' | 'dot'; height?: number
  level?: { value: number; name: string }; origin?: boolean; sky?: string[]; notes?: string[]; yTicks?: [number, string][]
}

function niceStep(range: number) {
  const raw = range / 4
  const power = 10 ** Math.floor(Math.log10(raw))
  return [1, 2, 2.5, 5, 10].map(n => n * power).find(n => n >= raw)!
}

/** One-axis SVG chart with a crosshair for pointer and arrow keys. */
export default function LineChart({ label, lines, ticks, titles = ticks, unit, digits = 1, min, max, kind = 'line', height = 340, level, origin, sky, notes, yTicks }: Props) {
  const [host, width] = useWidth<HTMLDivElement>()
  const [hover, setHover] = useState<number>()
  const known = lines.flatMap(line => line.values).filter((value): value is number => value != null)
  const top = max ?? Math.max(...known)
  const base = min ?? Math.min(...known)
  const step = niceStep(top - base || Math.abs(top) || 1)
  const y0 = min ?? Math.floor(base / step) * step
  const y1 = max ?? Math.max(y0 + step, Math.ceil(top / step) * step)
  const gridded = yTicks ?? Array.from({ length: Math.round((y1 - y0) / step) + 1 }, (_, i) => [y0 + i * step, String(Number((y0 + i * step).toFixed(2)))] as [number, string])
  const box = { left: 46, right: width < 560 ? 12 : 20, top: 16, bottom: 34 }
  const count = Math.max(1, ticks.length - 1)
  const inner = width - box.left - box.right
  const inset = kind === 'bar' ? inner / ticks.length / 2 : 0
  const x = (i: number) => box.left + inset + i / count * (inner - 2 * inset)
  const y = (value: number) => height - box.bottom - (value - y0) / (y1 - y0 || 1) * (height - box.top - box.bottom)
  const every = Math.ceil(ticks.length / Math.max(3, Math.floor(inner / 62)))

  function move(event: PointerEvent<HTMLDivElement>) {
    const offset = event.clientX - event.currentTarget.getBoundingClientRect().left
    setHover(Math.min(ticks.length - 1, Math.max(0, Math.round((offset - x(0)) / (x(count) - x(0) || 1) * count))))
  }
  function key(event: KeyboardEvent) {
    const shift = { ArrowRight: 1, ArrowLeft: -1 }[event.key]
    if (event.key === 'Escape') setHover(undefined)
    if (!shift) return
    event.preventDefault()
    setHover(at => Math.min(ticks.length - 1, Math.max(0, at == null ? 0 : at + shift)))
  }

  return <figure className="chart">
    {lines.length > 1 && <ul className="legend">{lines.map(line => <li key={line.name}><i style={{ background: line.color }} />{line.name}</li>)}</ul>}
    <div className="plot" ref={host} role="group" aria-label={`${label}. Use the left and right arrow keys to read values.`} tabIndex={0} onPointerMove={move} onPointerDown={move} onPointerLeave={() => setHover(undefined)} onKeyDown={key} onBlur={() => setHover(undefined)}>
      <svg width={width} height={height} role="img" aria-label={label}>
        {gridded.map(([value, text]) => <g key={value}>
          <line className="grid" x1={box.left} x2={width - box.right} y1={y(value)} y2={y(value)} />
          <text className="axis" x={box.left - 8} y={y(value) + 4} textAnchor="end">{text}</text>
        </g>)}
        {sky && sky.map((color, i) => <rect key={i} x={box.left + i / sky.length * inner} width={inner / sky.length + .5} y={height - box.bottom + 3} height={4} fill={color} />)}
        {ticks.map((tick, i) => i % every === 0 && <text key={i} className="axis" x={x(i)} y={height - 8} textAnchor="middle">{tick}</text>)}
        {level && level.value <= y1 && level.value >= y0 && <g className="level">
          <line x1={box.left} x2={width - box.right} y1={y(level.value)} y2={y(level.value)} />
          <text x={width - box.right} y={y(level.value) - 6} textAnchor="end">{level.name}</text>
        </g>}
        {hover != null && <line className="crosshair" x1={x(hover)} x2={x(hover)} y1={box.top} y2={height - box.bottom} />}
        {lines.map(line => {
          const points = line.values.map((value, i) => value == null ? null : [x(i), y(value)] as const)
          if (kind === 'bar') return <g key={line.name}>{points.map((point, i) => point && <rect key={i} x={point[0] - inner / ticks.length * .36} width={inner / ticks.length * .72} y={Math.min(point[1], y(y0) - 1.5)} height={Math.max(1.5, y(y0) - point[1])} fill={line.color} rx={2} />)}</g>
          const from = origin ? 1 : 0
          let open = false
          const path = points.map((point, i) => {
            if (!point || i < from) { open = false; return '' }
            const command = open ? 'L' : 'M'
            open = true
            return command + point[0].toFixed(1) + ',' + point[1].toFixed(1)
          }).join('')
          return <g key={line.name}>
            {kind === 'line' && <path className="series" d={path} stroke={line.color} />}
            {points.map((point, i) => point && (kind === 'dot' && i >= from || (!points[i - 1] && !points[i + 1])) && <circle key={i} cx={point[0]} cy={point[1]} r={4} fill={line.color} />)}
            {origin && points[0] && <circle className="origin" cx={points[0][0]} cy={points[0][1]} r={5} />}
            {hover != null && points[hover] && <circle className="focus-dot" cx={points[hover]![0]} cy={points[hover]![1]} r={5} fill={line.color} />}
          </g>
        })}
      </svg>
      {hover != null && <div className="tip" aria-live="polite" style={x(hover) > width / 2 ? { right: width - x(hover) + 14 } : { left: x(hover) + 14 }}>
        <p>{titles[hover]}</p>
        {lines.map(line => <p key={line.name}><i style={{ background: line.color }} /><strong>{line.values[hover]?.toFixed(digits) ?? 'No value'}</strong> {line.values[hover] == null ? '' : unit} {lines.length > 1 && <span>{line.name}</span>}</p>)}
        {notes?.[hover] && <p className="quiet">{notes[hover]}</p>}
      </div>}
    </div>
  </figure>
}

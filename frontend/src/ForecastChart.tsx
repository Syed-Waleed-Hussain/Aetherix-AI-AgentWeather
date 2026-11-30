import { useEffect, useRef } from 'react'
import { init, use, type ComposeOption } from 'echarts/core'
import { LineChart, type LineSeriesOption } from 'echarts/charts'
import { GridComponent, TooltipComponent, type GridComponentOption, type TooltipComponentOption } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'
import { displayValue, localTime, metrics, modelName, number, type Metric, type Prediction } from './data'
import { useReducedMotion } from './motion'

use([LineChart, GridComponent, TooltipComponent, CanvasRenderer])
type ChartOption = ComposeOption<LineSeriesOption | GridComponentOption | TooltipComponentOption>

export default function ForecastChart({ metric, rows, horizon, compact = false }: {
  metric: Metric; rows: Prediction[]; horizon: number; compact?: boolean
}) {
  const host = useRef<HTMLDivElement>(null)
  const chart = useRef<ReturnType<typeof init> | null>(null)
  const reduced = useReducedMotion()
  const label = metrics[metric][0]
  useEffect(() => {
    if (!host.current) return
    const element = host.current
    chart.current = init(element, undefined, { devicePixelRatio: Math.min(window.devicePixelRatio || 1, 2) })
    const observer = new ResizeObserver(() => chart.current?.resize())
    observer.observe(element)
    return () => { observer.disconnect(); chart.current?.dispose(); chart.current = null }
  }, [])
  useEffect(() => {
    if (!chart.current) return
    const [name, unit, , color] = metrics[metric]
    const byHour = new Map(rows.map(row => [row.horizon, row]))
    const points = Array.from({ length: horizon }, (_, i) => byHour.get(i + 1))
    const probability = metric === 'rain_occurred'
    const direction = metric === 'wind_direction_degrees'
    const zeroBaseline = probability || direction || metric === 'precipitation_mm' || metric === 'uv_index'
    const option: ChartOption = {
      animation: !reduced, animationDuration: 380, animationDurationUpdate: 260,
      grid: { left: 14, right: 22, top: 18, bottom: 10, outerBoundsMode: 'same', outerBoundsContain: 'all' },
      textStyle: { fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      xAxis: { type: 'category', boundaryGap: false,
        data: points.map((p, i) => p ? localTime(p.valid_at_utc, true) : '+' + (i + 1) + 'h'),
        axisLabel: { color: '#8b9cb9', hideOverlap: true, margin: 13, interval: 'auto' },
        axisTick: { show: false }, axisLine: { lineStyle: { color: '#24344d' } } },
      yAxis: { type: 'value', scale: !zeroBaseline, splitNumber: 4,
        min: zeroBaseline ? 0 : undefined,
        max: probability ? ({ max }) => Math.min(100, Math.max(5, Math.ceil(max / 5) * 5)) : direction ? 360 : undefined,
        axisLabel: { color: '#a8b9d1', formatter: probability ? '{value}%' : direction ? '{value}°' : undefined },
        splitLine: { lineStyle: { color: '#2a405b', type: 'dashed' } } },
      tooltip: { trigger: 'axis', confine: true, renderMode: 'richText', padding: 12,
        backgroundColor: '#121e33', borderColor: '#345170', textStyle: { color: '#edf5ff', fontSize: 12 },
        axisPointer: { type: 'line', lineStyle: { color } },
        formatter: (raw) => {
          const parameter = Array.isArray(raw) ? raw[0] : raw
          const row = points[parameter?.dataIndex]
          return row ? [localTime(row.valid_at_utc), name + '  ' + number(metric, row.value) + ' ' + unit,
            modelName(row.model.name), 'UTC  ' + row.valid_at_utc].join('\n') : 'Missing forecast'
        } },
      series: [{ name, type: 'line', data: points.map(row => row ? displayValue(metric, row.value) : null),
        showSymbol: rows.length === 1, symbolSize: 7, lineStyle: { color, width: 2.5 }, itemStyle: { color },
        areaStyle: metric === 'wind_direction_degrees' ? undefined : { color: {
          type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [{ offset: 0, color: color + '39' }, { offset: 1, color: color + '00' }],
        } } }],
    }
    chart.current.setOption(option, { notMerge: true })
  }, [metric, rows, horizon, reduced])
  return <div className={'forecast-chart' + (compact ? ' compact' : '')} ref={host} role="img" aria-label={label + ' forecast chart'} />
}

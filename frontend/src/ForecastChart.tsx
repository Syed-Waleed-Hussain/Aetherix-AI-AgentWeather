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
      animation: !reduced, animationDuration: 360, animationDurationUpdate: 280, animationEasing: 'cubicOut',
      grid: { left: 16, right: 24, top: compact ? 18 : 30, bottom: 10, outerBoundsMode: 'same', outerBoundsContain: 'all' },
      textStyle: { fontFamily: 'JetBrains Mono, monospace', fontSize: 11 },
      media: [{
        query: { maxWidth: 560 },
        option: {
          grid: { left: 8, right: 10, top: compact ? 12 : 24, bottom: 4 },
          xAxis: { axisLabel: { fontSize: 11, margin: 9 } },
          yAxis: { axisLabel: { fontSize: 11 }, nameGap: 10, nameTextStyle: { fontSize: 11 } },
        },
      }],
      xAxis: { type: 'category', boundaryGap: false,
        data: points.map((p, i) => p ? localTime(p.valid_at_utc, true) : '+' + (i + 1) + 'h'),
        axisLabel: { color: '#a8bbd6', hideOverlap: true, margin: 14, fontSize: 11, interval: 'auto' },
        axisTick: { show: false }, axisLine: { lineStyle: { color: '#23344e' } } },
      yAxis: { type: 'value', scale: !zeroBaseline, splitNumber: 4,
        name: compact ? undefined : unit,
        nameLocation: 'end', nameGap: 18,
        nameTextStyle: { color: '#8ba1be', align: 'left', fontSize: 10, padding: [0, 0, 4, -4] },
        min: zeroBaseline ? 0 : undefined,
        max: probability ? ({ max }) => Math.min(100, Math.max(5, Math.ceil(max / 5) * 5)) : direction ? 360 : undefined,
        axisLabel: { color: '#a8b8d0', formatter: probability ? '{value}%' : direction ? '{value}°' : undefined },
        splitLine: { lineStyle: { color: '#1e2e48', type: 'dashed', opacity: .85 } } },
      tooltip: { trigger: 'axis', confine: true, renderMode: 'richText', padding: 9,
        backgroundColor: '#0e1731', borderColor: '#2f4660', borderWidth: 1,
        extraCssText: 'border-radius:12px;box-shadow:0 18px 40px -18px rgba(0,0,0,.85);',
        textStyle: {
          color: '#edf5ff', fontSize: 12,
          rich: {
            title: { color: '#50ddff', fontFamily: 'JetBrains Mono, monospace', fontSize: 10, letterSpacing: 1, padding: [0, 0, 5, 0] },
            value: { color: '#edf5ff', fontFamily: 'Space Grotesk Variable, sans-serif', fontSize: 13, fontWeight: 600, padding: [0, 0, 4, 0] },
            muted: { color: '#a8bbd6', fontFamily: 'JetBrains Mono, monospace', fontSize: 10, lineHeight: 16 },
          },
        } as unknown as { color: string; fontSize: number },
        axisPointer: { type: 'line', lineStyle: { color, width: 1, type: 'dashed' } },
        formatter: (raw) => {
          const parameter = Array.isArray(raw) ? raw[0] : raw
          const row = points[parameter?.dataIndex]
          return row ? ['{title|' + localTime(row.valid_at_utc) + '}',
            '{value|' + name + '   ' + number(metric, row.value) + ' ' + unit + '}',
            '{muted|' + modelName(row.model.name) + '}',
            '{muted|UTC  ' + row.valid_at_utc + '}'].join('\n') : 'Missing forecast'
        } },
      series: [{ name, type: 'line', data: points.map(row => row ? displayValue(metric, row.value) : null),
        smooth: false, connectNulls: false, symbol: 'circle', showSymbol: rows.length < horizon || horizon <= 6, symbolSize: 7,
        lineStyle: { color, width: 2.5, shadowColor: color + '55', shadowBlur: 14, shadowOffsetY: 5 },
        itemStyle: { color, borderColor: '#0b122c', borderWidth: 2 },
        emphasis: { scale: 1.35, lineStyle: { width: 3 } },
        areaStyle: metric === 'wind_direction_degrees' ? undefined : { color: {
          type: 'linear', x: 0, y: 0, x2: 0, y2: 1,
          colorStops: [{ offset: 0, color: color + '52' }, { offset: .62, color: color + '18' }, { offset: 1, color: color + '00' }],
        } } }],
    }
    chart.current.setOption(option, { notMerge: true })
  }, [metric, rows, horizon, reduced, compact])
  return <div className={'forecast-chart' + (compact ? ' compact' : '')} ref={host} role="img" aria-label={label + ' forecast chart'} />
}

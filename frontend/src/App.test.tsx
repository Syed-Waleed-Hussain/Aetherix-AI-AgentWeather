import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { describe, expect, it, vi } from 'vitest'
import App from './App'
import { archivedRun, metricKeys, metrics, series, number, localTime, type Prediction } from './data'
import { useReducedMotion } from './motion'

vi.mock('./ForecastChart', () => ({ default: ({ metric, rows }: { metric: keyof typeof metrics; rows: Prediction[] }) =>
  <div role="img" aria-label={metrics[metric][0] + ' forecast chart'} data-points={rows.length} /> }))

function open(path = '/') {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(<QueryClientProvider client={client}><MemoryRouter initialEntries={[path]}><App /></MemoryRouter></QueryClientProvider>)
}

describe('archived weather workspace', () => {
  it('keeps the landing forecast synchronized with the selected Karachi hour', () => {
    open()
    const summary = screen.getByRole('region', { name: 'Karachi weather forecast' })
    const hours = screen.getByRole('region', { name: 'Hourly temperature' })
    const previous = within(hours).getByRole('button', { name: 'Previous hour' })
    fireEvent.click(within(hours).getByRole('button', { name: /00:00/ }))
    expect(previous).toBeDisabled()
    fireEvent.click(within(hours).getByRole('button', { name: 'Next hour' }))
    expect(previous).toBeEnabled()
    const point = series(archivedRun, 'temperature_c')[1]
    expect(within(summary).getByText(localTime(point.valid_at_utc))).toBeVisible()
    expect(within(summary).getByText(number('temperature_c', point.value))).toBeVisible()
    expect(within(summary).getAllByRole('definition').map(item => item.textContent)).toEqual(
      (['relative_humidity_percent', 'wind_speed_kmh', 'us_aqi'] as const).map(key =>
        number(key, series(archivedRun, key)[1].value) + ' ' + metrics[key][1]),
    )
  })

  it('renders the landing, reduced-motion artwork and dashboard navigation', async () => {
    open()
    expect(screen.getByRole('heading', { name: /intelligence beyond the forecast/i })).toBeVisible()
    expect(screen.getByAltText(/illustrated earth/i)).toBeVisible()
    expect(document.querySelector('canvas')).toBeNull()
    fireEvent.click(screen.getByRole('link', { name: 'Open Dashboard' }))
    expect(await screen.findByRole('heading', { name: 'Karachi weather intelligence' }, { timeout: 10_000 })).toBeVisible()
    const nav = screen.getByRole('navigation', { name: 'Workspace' })
    fireEvent.click(within(nav).getByRole('link', { name: 'Forecast' }))
    expect(await screen.findByRole('heading', { name: '24-hour forecast' }, { timeout: 5000 })).toBeVisible()
  }, 20_000)

  it('renders the stored inputs, local time and historical label in read-only mode', async () => {
    open('/dashboard')
    expect(await screen.findByText('HISTORICAL')).toBeVisible()
    expect(screen.getAllByText(/11 Nov 2026, 23:00 PKT/)[0]).toBeVisible()
    const facts = screen.getByRole('region', { name: 'Data freshness and provenance' })
    expect(within(facts).getByText('Historical demonstration')).toBeVisible()
    expect(within(facts).getByText('Expired · fixed archive')).toBeVisible()
    const inputs = screen.getByRole('region', { name: 'Saved inputs and forecast values' })
    expect(within(inputs).getByText('25.1')).toBeVisible()
    expect(within(inputs).getByText('69')).toBeVisible()
    expect(screen.getByRole('button', { name: 'Run forecast' })).toBeDisabled()
    expect(localTime('bad')).toBe('Unavailable')
    expect(number('rain_occurred', .23)).toBe('23.0')
  })

  it('displays the eight complete forecast series and clips the chosen horizon', async () => {
    open('/dashboard/forecast')
    for (const metric of metricKeys) {
      const [label] = metrics[metric]
      fireEvent.click(await screen.findByRole('button', { name: label }))
      expect(await screen.findByRole('img', { name: label + ' forecast chart' })).toHaveAttribute('data-points', '24')
      const points = series(archivedRun, metric)
      expect(points.map(point => point.horizon)).toEqual(Array.from({ length: 24 }, (_, i) => i + 1))
    }
    fireEvent.change(screen.getByRole('combobox', { name: 'Horizon' }), { target: { value: '6' } })
    expect(screen.getByRole('img', { name: 'Air quality forecast chart' })).toHaveAttribute('data-points', '6')
    fireEvent.click(screen.getByRole('button', { name: 'Temperature' }))
    const readings = series(archivedRun, 'temperature_c', 6).map(row => row.value)
    const range = screen.getByLabelText('Forecast value range')
    expect(range).toHaveTextContent('LOW' + Math.min(...readings).toFixed(1))
    expect(range).toHaveTextContent('HIGH' + Math.max(...readings).toFixed(1))
  })

  it('switches the responsive metric selector to the archived precipitation series', async () => {
    open('/dashboard/forecast')
    fireEvent.change(await screen.findByRole('combobox', { name: 'Metric' }), { target: { value: 'precipitation_mm' } })
    expect(await screen.findByRole('img', { name: 'Precipitation forecast chart' })).toHaveAttribute('data-points', '24')
    expect(screen.getByText('All 24 hourly values are 0.00 mm.')).toBeVisible()
  })

  it('filters archived alerts and uses the audience-specific rule', async () => {
    open('/dashboard/alerts')
    expect(await screen.findByText('1 alert window')).toBeVisible()
    fireEvent.change(screen.getByRole('combobox', { name: 'Audience' }), { target: { value: 'outdoor_workers' } })
    expect(screen.getByText('Use shade during breaks and wear protective clothing.')).toBeVisible()
    fireEvent.change(screen.getByRole('combobox', { name: 'Severity' }), { target: { value: 'high' } })
    expect(screen.getByText('No alert windows match these filters.')).toBeVisible()
    fireEvent.click(screen.getByRole('button', { name: 'Clear filters' }))
    expect(screen.getByText('1 alert window')).toBeVisible()
    expect(screen.getByRole('combobox', { name: 'Audience' })).toHaveValue('outdoor_workers')
  })

  it('retains the saved report and provider label', async () => {
    open('/dashboard/reports')
    expect(await screen.findByText('Deterministic template')).toBeVisible()
    for (const line of archivedRun.report!.text.split('\n').filter(Boolean)) {
      expect(screen.getByText(line, { exact: true })).toBeVisible()
    }
  })

  it('keeps the two matched cohorts separate', async () => {
    open('/dashboard/models')
    expect(await screen.findByRole('heading', { name: 'LSTM matched holdout' })).toBeVisible()
    expect(screen.getAllByText('2,594').length).toBeGreaterThan(0)
    fireEvent.change(screen.getByRole('combobox', { name: 'Test cohort' }), { target: { value: 'SARIMAX' } })
    expect(screen.getByRole('heading', { name: 'SARIMAX matched holdout' })).toBeVisible()
    expect(screen.queryByText('2,594')).not.toBeInTheDocument()
    expect(screen.getAllByText('2,617').length).toBeGreaterThan(0)
  })

  it('shows bundled EDA and lets readers switch between saved SHAP explanations', async () => {
    open('/dashboard/models')
    expect(await screen.findByRole('heading', { name: 'Exploratory data analysis' })).toBeVisible()
    expect(screen.getByRole('heading', { name: 'SHAP feature contributions' })).toBeVisible()
    const model = screen.getByRole('combobox', { name: 'Saved model' })
    expect(model).toHaveValue('0')
    fireEvent.change(model, { target: { value: '1' } })
    expect(model).toHaveValue('1')
    expect(screen.getByText(/64 held-out hours/)).toBeVisible()
  })

  it('renders archived statuses and the unverified cloud state', async () => {
    open('/dashboard/agents')
    expect(await screen.findByRole('heading', { name: 'Agent execution flow' })).toBeVisible()
    expect(screen.getAllByText('ok')).toHaveLength(4)
    expect(screen.getByText(/full decision history requires local sqlite/i)).toBeVisible()
    fireEvent.click(screen.getByRole('link', { name: 'MLOps monitor' }))
    expect(await screen.findByText('unverified', { exact: true })).toBeVisible()
  })

  it('uses the operating system reduced-motion preference', () => {
    function Preference() { return <span>{useReducedMotion() ? 'reduced' : 'full'}</span> }
    render(<Preference />)
    expect(screen.getByText('reduced')).toBeVisible()
  })

  it('opens mobile navigation and returns keyboard focus on Escape', async () => {
    open('/dashboard')
    const trigger = await screen.findByRole('button', { name: 'Open workspace navigation' })
    fireEvent.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'true')
    expect(screen.getByRole('button', { name: 'Close navigation' })).toHaveFocus()
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(trigger).toHaveFocus()
  })
})

import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router-dom'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { describe, expect, it, vi } from 'vitest'
import App from './App'
import { archivedRun, metricKeys, metrics, series, number, localTime, type Prediction } from './data'
import LineChart from './LineChart'
import { sunEvents } from './sky'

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
    fireEvent.change(within(summary).getByRole('slider', { name: 'Forecast hour' }), { target: { value: '1' } })
    const point = series(archivedRun, 'temperature_c')[1]
    expect(within(summary).getByText(localTime(point.valid_at_utc))).toBeVisible()
    expect(summary).toHaveTextContent(number('temperature_c', point.value) + ' °C')
    const shown = within(summary).getAllByRole('definition').map(item => item.textContent)
    for (const key of ['relative_humidity_percent', 'wind_speed_kmh', 'us_aqi'] as const) {
      expect(shown.some(text => text?.startsWith(number(key, series(archivedRun, key)[1].value) + ' ' + metrics[key][1]))).toBe(true)
    }
  })

  it('opens the dashboard and its pages from the home page', async () => {
    open()
    expect(screen.getByRole('heading', { level: 1, name: /karachi.s next 24\shours/i })).toBeVisible()
    fireEvent.click(screen.getByRole('link', { name: 'Open the dashboard' }))
    expect(await screen.findByRole('heading', { name: 'Karachi, next 24 hours' }, { timeout: 10_000 })).toBeVisible()
    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('link', { name: 'Forecast' }))
    expect(await screen.findByRole('heading', { name: '24-hour forecast' }, { timeout: 5000 })).toBeVisible()
  }, 20_000)

  it('renders the stored inputs, local time and historical label in read-only mode', async () => {
    open('/dashboard')
    expect(await screen.findByText('Historical')).toBeVisible()
    expect(screen.getAllByText(/11 Nov 2026, 23:00 PKT/)[0]).toBeVisible()
    const facts = screen.getByRole('region', { name: 'Data freshness and provenance' })
    expect(within(facts).getByText('Historical demonstration')).toBeVisible()
    expect(within(facts).getByText('Expired, fixed archive')).toBeVisible()
    expect(within(facts).getByText(/does not describe the weather now/)).toBeVisible()
    const inputs = screen.getByRole('region', { name: 'Saved inputs and forecast values' })
    expect(within(inputs).getAllByText('25.1')[0]).toBeVisible()
    expect(within(inputs).getAllByText('69')[0]).toBeVisible()
    expect(localTime('bad')).toBe('Unavailable')
    expect(number('rain_occurred', .23)).toBe('23.0')
  })

  it('displays the eight complete forecast series and clips the chosen horizon', async () => {
    open('/dashboard/forecast')
    for (const metric of metricKeys) {
      const [label] = metrics[metric]
      fireEvent.click(await screen.findByRole('button', { name: new RegExp('^' + label) }))
      expect(await screen.findByRole('img', { name: label + ' forecast chart' })).toHaveAttribute('data-points', '24')
      const points = series(archivedRun, metric)
      expect(points.map(point => point.horizon)).toEqual(Array.from({ length: 24 }, (_, i) => i + 1))
    }
    fireEvent.change(screen.getByRole('combobox', { name: 'Horizon' }), { target: { value: '6' } })
    expect(screen.getByRole('img', { name: 'Air quality forecast chart' })).toHaveAttribute('data-points', '6')
    fireEvent.click(screen.getByRole('button', { name: /^Temperature/ }))
    const readings = series(archivedRun, 'temperature_c', 6).map(row => row.value)
    const range = screen.getByLabelText('Forecast value range')
    expect(range).toHaveTextContent('Low' + Math.min(...readings).toFixed(1))
    expect(range).toHaveTextContent('High' + Math.max(...readings).toFixed(1))
  }, 20_000)

  it('explains a flat precipitation series in words', async () => {
    open('/dashboard/forecast')
    fireEvent.click(await screen.findByRole('button', { name: /^Precipitation/ }))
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
    expect(await screen.findByText('Written from a fixed template')).toBeVisible()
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
    expect(screen.getByRole('heading', { name: 'What drives a forecast' })).toBeVisible()
    const model = screen.getByRole('combobox', { name: 'Explained model' })
    expect(model).toHaveValue('0')
    fireEvent.change(model, { target: { value: '1' } })
    expect(model).toHaveValue('1')
    expect(screen.getByText(/64 held-out hours/)).toBeVisible()
  })

  it('renders archived statuses and dated cloud records', async () => {
    open('/dashboard/agents')
    expect(await screen.findByRole('heading', { name: 'Execution trace' })).toBeVisible()
    expect(screen.getAllByText('ok')).toHaveLength(4)
    expect(screen.getByText(/keeps only the final status/i)).toBeVisible()
    fireEvent.click(screen.getByRole('link', { name: 'Monitoring' }))
    expect(await screen.findByText('Checked 1 January 2027')).toBeVisible()
    expect(screen.getByText(/does not connect to Hopsworks/)).toBeVisible()
  })

  it('opens mobile navigation and returns keyboard focus on Escape', () => {
    open('/dashboard')
    const trigger = screen.getByRole('button', { name: 'Open navigation' })
    fireEvent.click(trigger)
    expect(trigger).toHaveAttribute('aria-expanded', 'true')
    fireEvent.keyDown(window, { key: 'Escape' })
    expect(trigger).toHaveAttribute('aria-expanded', 'false')
    expect(trigger).toHaveFocus()
  })
})

describe('charts and sky', () => {
  it('places the sun over Karachi within a few minutes of the almanac', () => {
    const [rise, set] = sunEvents(Date.parse('2027-01-01T00:00:00Z'), Date.parse('2027-01-01T18:00:00Z'))
    expect(rise.kind + ' ' + localTime(new Date(rise.time).toISOString(), true)).toMatch(/^Sunrise 07:1\d$/)
    expect(set.kind + ' ' + localTime(new Date(set.time).toISOString(), true)).toMatch(/^Sunset 17:5\d$/)
  })

  it('reads chart values with the arrow keys', () => {
    render(<LineChart label="Test chart" unit="°C" ticks={['00:00', '01:00']} lines={[{ name: 'Temperature', color: 'red', values: [20, 21.5] }]} />)
    const plot = screen.getByRole('group', { name: /Test chart/ })
    fireEvent.keyDown(plot, { key: 'ArrowRight' })
    expect(plot).toHaveTextContent('20.0')
    fireEvent.keyDown(plot, { key: 'ArrowRight' })
    expect(plot).toHaveTextContent('21.5')
  })
})

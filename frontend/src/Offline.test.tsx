import { fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import Dashboard from './Dashboard'
import { Operations } from './Diagnostics'
import { archivedRun } from './data'

vi.mock('./data', async (importOriginal) => ({
  ...await importOriginal<typeof import('./data')>(), apiBase: 'http://127.0.0.1:8000',
}))
afterEach(() => vi.unstubAllGlobals())
it('shows the real archive and disables execution if the configured API is unreachable', async () => {
  const fetch = vi.fn().mockRejectedValue(new TypeError('Network unavailable'))
  vi.stubGlobal('fetch', fetch)
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={['/agents']}><Dashboard /></MemoryRouter></QueryClientProvider>)
  expect(await screen.findByText(/local API unavailable/i)).toBeVisible()
  expect(screen.getByText('Historical')).toBeVisible()
  expect(screen.queryByRole('button', { name: /run.*forecast/i })).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: 'Reconnect' }))
  expect(fetch).toHaveBeenCalledTimes(2)
})

it('falls back to the archive when the workspace response is malformed', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}')))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={['/agents']}><Dashboard /></MemoryRouter></QueryClientProvider>)
  expect(await screen.findByText(/local API unavailable/i)).toBeVisible()
  expect(screen.getByText('Historical')).toBeVisible()
})

it('exposes failed Groq calls with sanitized timing in agent operations', () => {
  render(<MemoryRouter><Operations run={archivedRun} online select={vi.fn()} history={[
    { request_id: 'recorded', mode: 'current', llm_failure: 'groq_rate_limited', llm_latency_ms: 125 },
  ]} /></MemoryRouter>)
  expect(screen.getByRole('heading', { name: 'Failed LLM calls' })).toBeVisible()
  expect(screen.getByText(/rate limited.*125 ms/i)).toBeVisible()
})

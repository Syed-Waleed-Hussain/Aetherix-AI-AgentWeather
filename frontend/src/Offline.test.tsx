import { fireEvent, render, screen } from '@testing-library/react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, expect, it, vi } from 'vitest'
import Dashboard from './Dashboard'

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
  expect(screen.getByText('HISTORICAL')).toBeVisible()
  expect(screen.getByRole('button', { name: 'Run forecast' })).toBeDisabled()
  fireEvent.click(screen.getByRole('button', { name: 'Reconnect' }))
  expect(fetch).toHaveBeenCalledTimes(2)
})

it('falls back to the archive when the workspace response is malformed', async () => {
  vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}')))
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={client}><MemoryRouter initialEntries={['/agents']}><Dashboard /></MemoryRouter></QueryClientProvider>)
  expect(await screen.findByText(/local API unavailable/i)).toBeVisible()
  expect(screen.getByText('HISTORICAL')).toBeVisible()
})

import { lazy, Suspense, useEffect, useState } from 'react'
import { Link, Route, Routes, useLocation } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { apiBase, archivedRun, audiences, callApi, localTime, readApi, readWorkspace, type Audience, type Run, type RunSummary } from './data'
import { useFeed } from './live'
import { navigation } from './Shell'
import { DataStatus, Freshness } from './ViewParts'
import { Alerts, Forecast, Overview, Reports } from './Views'

const Models = lazy(() => import('./Diagnostics').then(module => ({ default: module.Models })))
const Operations = lazy(() => import('./Diagnostics').then(module => ({ default: module.Operations })))
const Mlops = lazy(() => import('./Diagnostics').then(module => ({ default: module.Mlops })))

export default function Dashboard() {
  const { pathname } = useLocation()
  const [selected, setSelected] = useState('')
  const [audience, setAudience] = useState<Audience>('general')
  const client = useQueryClient()
  const base = useQuery({ queryKey: ['workspace'], queryFn: ({ signal }) => readWorkspace(AbortSignal.any([signal, AbortSignal.timeout(8000)])), enabled: Boolean(apiBase) })
  const online = Boolean(apiBase && base.isSuccess && !base.isError)
  const live = useFeed(!apiBase || base.isError)
  const feed = online ? undefined : live.data
  const history = useQuery({ queryKey: ['history'], queryFn: ({ signal }) => readApi<RunSummary[]>('agents/history', signal), enabled: online })
  const replay = useQuery({ queryKey: ['replay', selected], queryFn: ({ signal }) => readApi<Run>('agents/runs/' + encodeURIComponent(selected), signal), enabled: online && Boolean(selected) })
  const mutation = useMutation({
    mutationFn: () => callApi<Run>('agents/run', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ horizon: 24, audience }),
    }),
    onSuccess: (run) => {
      if (run.request_id) {
        client.setQueryData(['replay', run.request_id], run)
        setSelected(run.request_id)
      }
      void client.invalidateQueries({ queryKey: ['history'] })
      void client.invalidateQueries({ queryKey: ['workspace'] })
    },
  })
  const connecting = Boolean(apiBase && base.isPending) || (!online && live.isLoading)
  const run = online ? (selected ? replay.data : base.data) : connecting ? undefined : feed?.run ?? archivedRun
  const localEnabled = Boolean(online && base.data?.inference_enabled)
  const active = navigation.find(([path]) => '/dashboard' + path === pathname.replace(/\/$/, ''))?.[1]
  useEffect(() => {
    document.title = (active ?? 'Page not found') + ' | Aetherix AI'
  }, [active])
  return <main id="main" className="page">
        {run && <Freshness run={run} />}
        {!online && live.isError && <div className="notice" role="status">The live forecast could not be loaded. You are seeing a saved example from November 2026. <button onClick={() => void live.refetch()}>Try again</button></div>}
        {apiBase && base.isError && <div className="notice" role="status">Local API unavailable. Showing the {feed ? 'public forecast' : 'bundled historical forecast'}. <button onClick={() => void base.refetch()}>Reconnect</button></div>}
        {online && <div className="run-toolbar">
          <label>Saved run<select value={selected} onChange={event => setSelected(event.target.value)}>
            <option value="">Latest completed forecast</option>
            {history.data?.map(item => item.request_id && <option key={item.request_id} value={item.request_id}>{localTime(item.issue_utc)} ({item.request_id.slice(0, 8)}, {item.mode})</option>)}
            {selected && !history.data?.some(item => item.request_id === selected) && <option value={selected}>{selected.slice(0, 8)}</option>}
          </select></label>
          <label>Run audience<select value={audience} onChange={event => setAudience(event.target.value as Audience)}>
            {Object.entries(audiences).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select></label>
          <button className="button" disabled={!localEnabled || mutation.isPending} onClick={() => mutation.mutate()}>
            {mutation.isPending ? 'Running the agents…' : 'Run 24-hour forecast'}
          </button>
          {!localEnabled && <small>Set AETHERIX_ENABLE_INFERENCE=1 and restart the API to run forecasts.</small>}
        </div>}
        {history.isError && <div className="notice" role="status">Local run history is unavailable.</div>}
        {mutation.isError && <div className="notice" role="alert">{mutation.error.message}</div>}
        {mutation.isPending && <div className="notice" role="status">The four agents are running. Results appear when the run is saved.</div>}
        {run ? <Suspense fallback={<div className="waiting" role="status">Loading this page…</div>}>
          <div className="route" key={pathname}><Routes>
          <Route index element={<Overview run={run} />} />
          <Route path="forecast" element={<Forecast run={run} />} />
          <Route path="alerts" element={<Alerts run={run} />} />
          <Route path="reports" element={<Reports run={run} />} />
          <Route path="models" element={<Models online={online} />} />
          <Route path="agents" element={<Operations run={run} history={history.data ?? feed?.history} calls={feed?.llm_calls} online={online} select={setSelected} />} />
          <Route path="mlops" element={<Mlops run={run} history={history.data ?? feed?.history} online={online} />} />
          <Route path="*" element={<section className="block"><h1>Page not found</h1><Link to="/dashboard">Go to the overview</Link></section>} />
          </Routes></div>
          <DataStatus run={run} />
        </Suspense> : replay.isError ? <div className="notice" role="alert">
          That saved run could not be loaded. <button onClick={() => setSelected('')}>Show the latest forecast</button>
        </div> : <div className="waiting" role="status">{connecting ? apiBase && base.isPending ? 'Connecting to the local API…' : 'Loading the latest forecast…' : 'Loading the saved run…'}</div>}
  </main>
}

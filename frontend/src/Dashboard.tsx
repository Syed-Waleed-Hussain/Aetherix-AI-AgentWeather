import { lazy, Suspense, useEffect, useRef, useState, type ReactNode } from 'react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router-dom'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Activity, Archive, ChartNoAxesCombined, ChevronRight, CloudSun, FileText, Gauge, Layers3, Menu, Orbit, Play, RadioTower, ShieldAlert, Workflow, X } from 'lucide-react'
import { Brand } from './App'
import { apiBase, archivedRun, audiences, callApi, localTime, readApi, readWorkspace, type Audience, type Run, type RunSummary } from './data'
import { statusLabels, useFeed } from './live'
import { useRouteMotion } from './motion'
import { DataStatus } from './ViewParts'
import { Alerts, Forecast, Overview, Reports } from './Views'

const Models = lazy(() => import('./Diagnostics').then(module => ({ default: module.Models })))
const Operations = lazy(() => import('./Diagnostics').then(module => ({ default: module.Operations })))
const Mlops = lazy(() => import('./Diagnostics').then(module => ({ default: module.Mlops })))

function RouteContent({ pathname, children }: { pathname: string; children: ReactNode }) {
  const section = useRef<HTMLDivElement>(null)
  useRouteMotion(section, pathname)
  return <div ref={section}>{children}</div>
}

const navigation = [
  ['', 'Overview', Gauge], ['/forecast', 'Forecast', ChartNoAxesCombined],
  ['/alerts', 'Alert center', ShieldAlert], ['/reports', 'Weather reports', FileText],
  ['/models', 'Model intelligence', Layers3], ['/agents', 'Agent operations', Workflow],
  ['/mlops', 'MLOps monitor', RadioTower],
] as const

export default function Dashboard() {
  const { pathname } = useLocation()
  const [menu, setMenu] = useState(false)
  const [selected, setSelected] = useState('')
  const [audience, setAudience] = useState<Audience>('general')
  const menuTrigger = useRef<HTMLButtonElement>(null)
  const menuClose = useRef<HTMLButtonElement>(null)
  const restoreFocus = useRef(false)
  function closeMenu() {
    setMenu(false)
    restoreFocus.current = true
  }
  useEffect(() => {
    if (!menu) {
      if (restoreFocus.current) menuTrigger.current?.focus()
      restoreFocus.current = false
      return
    }
    menuClose.current?.focus()
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') closeMenu()
    }
    const desktop = window.matchMedia('(min-width: 801px)')
    const dismiss = () => { if (desktop.matches) setMenu(false) }
    desktop.addEventListener('change', dismiss)
    window.addEventListener('keydown', escape)
    return () => {
      desktop.removeEventListener('change', dismiss)
      window.removeEventListener('keydown', escape)
    }
  }, [menu])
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
  const mode = online ? 'Local workspace' : apiBase ? base.isPending ? 'Connecting to local API' : feed ? 'Local API offline · live feed' : 'Offline · bundled archive' : feed ? 'Public live feed' : 'Hosted demo'
  const active = navigation.find(([path]) => '/dashboard' + path === pathname.replace(/\/$/, ''))?.[1]
  useEffect(() => {
    document.title = (active ?? 'Page unavailable') + ' | Aetherix AI'
  }, [active])
  return <div className="workspace">
    <a inert={menu} className="skip" href="#workspace-main">Skip to content</a>
    <aside className={'sidebar' + (menu ? ' is-open' : '')} id="workspace-nav">
      <div className="sidebar-brand"><Brand /><button className="icon-button mobile-only" ref={menuClose} aria-label="Close navigation" onClick={closeMenu}><X size={19} /></button></div>
      <div className="side-context"><span className="side-context-icon"><Orbit size={19} /></span><div>Karachi workspace<small>WEATHER INTELLIGENCE</small></div><span className="side-context-dot" aria-hidden="true" /></div>
      <p className="nav-label">WORKSPACE</p>
      <nav aria-label="Workspace">{navigation.map(([path, label, Icon]) =>
        <NavLink end to={'/dashboard' + path} key={label} onClick={() => { if (menu) closeMenu() }}><Icon size={17} />{label}<span className="nav-active-dot" aria-hidden="true" /></NavLink>)}</nav>
      <div className="sidebar-bottom"><span className="signal" /><div>{mode}<small>{online ? 'LOOPBACK API' : feed ? 'PIPELINE FORECASTS' : 'ARCHIVED FORECASTS'}</small></div></div>
    </aside>
    {menu && <button aria-label="Close navigation overlay" tabIndex={-1} className="menu-overlay" onClick={closeMenu} />}
    <div className="workspace-body" inert={menu}>
      <header className="workspace-top">
        <div className="breadcrumb"><button className="icon-button mobile-only" ref={menuTrigger} onClick={() => setMenu(!menu)} aria-expanded={menu} aria-controls="workspace-nav" aria-label="Open workspace navigation"><Menu size={22} /></button><span className="desktop-label">Workspace</span><ChevronRight size={14} className="desktop-label" /><strong>{active ?? 'Page unavailable'}</strong></div>
        <div className="top-mode"><span className={'mode-dot' + (online || feed ? ' is-live' : '')} aria-hidden="true" /><Activity size={15} /><span>{mode}</span></div>
      </header>
      <main id="workspace-main" className="workspace-main">
        <div className="workspace-context">
          <div className="context-strip">
            <span className="context-city"><CloudSun size={17} /> Karachi, Pakistan</span>
            <span className={'chip ' + (run && ['historical', 'stale_current', 'archived_current'].includes(run.data_status) ? 'amber-chip' : '')}>{run ? statusLabels[run.data_status] : replay.isError ? 'UNAVAILABLE' : 'LOADING'}</span>
            <span className="context-issue"><Archive size={15} /> {run ? 'Issue ' + localTime(run.issue_utc) : replay.isError ? 'Issue unavailable' : 'Issue time pending'}</span>
          </div>
          {!online && !connecting && <div className="archive-toolbar">
            <button className="button secondary" disabled aria-describedby="read-only-reason"><Play size={14} />Run forecast</button>
            <small id="read-only-reason">Local API required</small>
          </div>}
        </div>
        {run && <DataStatus run={run} attribution={feed?.attribution} />}
        {!online && live.isError && <div className="notice" role="status">Live feed unavailable. Showing the historical demonstration.</div>}
        {apiBase && base.isError && <div className="notice" role="status">Local API unavailable. Showing the {feed ? 'public pipeline feed' : 'bundled historical forecast'}. <button onClick={() => void base.refetch()}>Reconnect</button></div>}
        {online && <div className="run-toolbar">
          <label>Saved run<select value={selected} onChange={event => setSelected(event.target.value)}>
            <option value="">Latest completed forecast</option>
            {history.data?.map(item => item.request_id && <option key={item.request_id} value={item.request_id}>{localTime(item.issue_utc)} · {item.request_id.slice(0, 8)} · {item.mode}</option>)}
            {selected && !history.data?.some(item => item.request_id === selected) && <option value={selected}>{selected.slice(0, 8)}</option>}
          </select></label>
          <label>Run audience<select value={audience} onChange={event => setAudience(event.target.value as Audience)}>
            {Object.entries(audiences).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          </select></label>
          <button className="button primary" disabled={!localEnabled || mutation.isPending} onClick={() => mutation.mutate()}>
            <Play size={14} />{mutation.isPending ? 'Running LangGraph…' : 'Run 24-hour forecast'}
          </button>
          {!localEnabled && <small>Local inference requires opt-in and fitted artifacts.</small>}
        </div>}
        {history.isError && <div className="notice" role="status">Local run history is unavailable.</div>}
        {mutation.isError && <div className="notice" role="alert">{mutation.error.message}</div>}
        {mutation.isPending && <div className="notice" role="status">The local workflow is executing. Node outcomes appear after they are recorded.</div>}
        {run ? <Suspense fallback={<div className="view-loading route-placeholder" role="status">
          <span className="skeleton skeleton-eyebrow" /><span className="skeleton skeleton-title" /><span className="skeleton skeleton-copy" />
          <span className="skeleton skeleton-panel" /><span className="visually-hidden">Loading workspace view…</span>
        </div>}>
          <RouteContent pathname={pathname}><Routes>
          <Route index element={<Overview run={run} />} />
          <Route path="forecast" element={<Forecast run={run} />} />
          <Route path="alerts" element={<Alerts run={run} />} />
          <Route path="reports" element={<Reports run={run} />} />
          <Route path="models" element={<Models online={online} />} />
          <Route path="agents" element={<Operations run={run} history={history.data ?? feed?.history} calls={feed?.llm_calls} online={online} select={setSelected} />} />
          <Route path="mlops" element={<Mlops run={run} history={history.data ?? feed?.history} online={online} />} />
          <Route path="*" element={<section className="panel"><h1>Page unavailable</h1><Link to="/dashboard">Return to overview</Link></section>} />
          </Routes></RouteContent>
        </Suspense> : replay.isError ? <div className="notice" role="alert">
          Saved run unavailable. <button onClick={() => setSelected('')}>Return to latest forecast</button>
        </div> : <div className="view-loading route-placeholder" role="status">
          <p>{connecting ? apiBase && base.isPending ? 'Connecting to local API…' : 'Loading the latest forecast…' : 'Loading saved run…'}</p>
          <span className="skeleton skeleton-title" /><span className="skeleton skeleton-panel" />
        </div>}
        <footer className="workspace-footer"><Brand /><span>Asia/Karachi · UTC+05:00</span></footer>
      </main>
    </div>
  </div>
}

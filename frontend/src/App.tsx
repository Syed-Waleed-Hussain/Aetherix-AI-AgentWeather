import { Suspense, lazy, useEffect, useRef } from 'react'
import { Link, Route, Routes, useLocation } from 'react-router-dom'
import { Orbit } from 'lucide-react'
import Landing from './Landing'

const Dashboard = lazy(() => import('./Dashboard'))
export function Brand() {
  return <Link className="brand" to="/" aria-label="Aetherix AI home"><span className="brand-icon"><Orbit size={22} /></span><span>AETHERIX<span className="brand-ai"> AI</span></span></Link>
}

function RouteLoading({ label = 'Opening intelligence workspace…' }: { label?: string }) {
  return <main className="route-loading" role="status" aria-live="polite">
    <span className="loader-orbit" aria-hidden="true"><Orbit size={25} /></span>
    <span className="loader-label">{label}</span>
    <span className="loader-track" aria-hidden="true"><i /></span>
  </main>
}

function ScrollProgress() {
  const bar = useRef<HTMLDivElement>(null)
  useEffect(() => {
    let frame = 0
    const paint = () => {
      frame = 0
      const max = document.documentElement.scrollHeight - window.innerHeight
      bar.current?.style.setProperty('--scroll-progress', String(max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0))
    }
    const queue = () => { if (!frame) frame = window.requestAnimationFrame(paint) }
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(queue)
    observer?.observe(document.body)
    paint()
    window.addEventListener('scroll', queue, { passive: true })
    window.addEventListener('resize', queue)
    return () => {
      observer?.disconnect()
      if (frame) window.cancelAnimationFrame(frame)
      window.removeEventListener('scroll', queue)
      window.removeEventListener('resize', queue)
    }
  }, [])
  return <div className="scroll-progress" ref={bar} aria-hidden="true"><span /></div>
}

export default function App() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView()
    else window.scrollTo({ top: 0, behavior: 'instant' })
    if (!pathname.startsWith('/dashboard')) document.title = 'Aetherix AI | Weather Intelligence'
  }, [pathname, hash])
  return <>
    <ScrollProgress />
    <Suspense fallback={<RouteLoading />}>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/dashboard/*" element={<Dashboard />} />
        <Route path="*" element={<main className="route-loading"><h1>Page unavailable</h1><Link className="button primary" to="/">Back to Aetherix</Link></main>} />
      </Routes>
    </Suspense>
  </>
}

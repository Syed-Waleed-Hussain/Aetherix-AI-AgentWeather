import { Suspense, lazy, useEffect } from 'react'
import { Link, Route, Routes, useLocation } from 'react-router-dom'
import { Orbit } from 'lucide-react'
import Landing from './Landing'

const Dashboard = lazy(() => import('./Dashboard'))
export function Brand() {
  return <Link className="brand" to="/" aria-label="Aetherix AI home"><span className="brand-icon"><Orbit size={22} /></span><span>AETHERIX<span className="brand-ai"> AI</span></span></Link>
}

export default function App() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView()
    else window.scrollTo(0, 0)
    document.title = pathname.startsWith('/dashboard') ? 'Workspace | Aetherix AI' : 'Aetherix AI | Weather Intelligence'
  }, [pathname, hash])
  return <Suspense fallback={<main className="route-loading" role="status">Opening intelligence workspace…</main>}>
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/dashboard/*" element={<Dashboard />} />
      <Route path="*" element={<main className="route-loading"><h1>Page unavailable</h1><Link className="button primary" to="/">Back to Aetherix</Link></main>} />
    </Routes>
  </Suspense>
}

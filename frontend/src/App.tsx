import { Suspense, lazy, useEffect } from 'react'
import { Link, Route, Routes, useLocation } from 'react-router-dom'
import Landing from './Landing'
import { Footer, Header } from './Shell'

const Dashboard = lazy(() => import('./Dashboard'))

export default function App() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView()
    else window.scrollTo({ top: 0, behavior: 'instant' })
    if (!pathname.startsWith('/dashboard')) document.title = 'Aetherix AI | Karachi weather forecast'
  }, [pathname, hash])
  return <>
    <a className="skip" href="#main">Skip to content</a>
    <Header />
    <Suspense fallback={<main id="main" className="page" role="status"><p className="quiet">Loading the forecast workspace…</p></main>}>
      <Routes>
        <Route path="/" element={<Landing />} />
        <Route path="/dashboard/*" element={<Dashboard />} />
        <Route path="*" element={<main id="main" className="page"><h1>Page not found</h1><p><Link to="/">Go to the home page</Link></p></main>} />
      </Routes>
    </Suspense>
    <Footer />
  </>
}

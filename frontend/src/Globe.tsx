import { Component, lazy, Suspense, useEffect, useRef, useState, type ReactNode } from 'react'
import { useReducedMotion } from './motion'

const GlobeScene = lazy(() => import('./GlobeScene'))

class SceneBoundary extends Component<{ children: ReactNode; onFailure: () => void }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  componentDidCatch() { this.props.onFailure() }
  render() { return this.state.failed ? null : this.props.children }
}

export default function Globe() {
  const ref = useRef<HTMLDivElement>(null)
  const reduced = useReducedMotion()
  const [supported, setSupported] = useState(false)
  const [visible, setVisible] = useState(false)
  const [started, setStarted] = useState(false)
  const [ready, setReady] = useState(false)
  useEffect(() => {
    if (reduced) { setReady(false); return }
    try {
      const context = document.createElement('canvas').getContext('webgl2')
      if (!context) return
      context.getExtension('WEBGL_lose_context')?.loseContext()
      setSupported(true)
    } catch { return }
    const node = ref.current
    if (!node || !('IntersectionObserver' in window)) {
      setVisible(true)
      setStarted(true)
      return
    }
    const observer = new IntersectionObserver(([entry]) => {
      setVisible(entry.isIntersecting && !document.hidden)
      if (entry.isIntersecting) setStarted(true)
    })
    observer.observe(node)
    const syncVisibility = () => {
      if (document.hidden) setVisible(false)
      else { observer.unobserve(node); observer.observe(node) }
    }
    document.addEventListener('visibilitychange', syncVisibility)
    return () => {
      observer.disconnect()
      document.removeEventListener('visibilitychange', syncVisibility)
    }
  }, [reduced])
  const enhanced = !reduced && supported && started && ready
  return <div className={'globe-assembly' + (enhanced ? ' enhanced' : '')} ref={ref} data-globe>
    <div className="orbit-ring orbit-outer" aria-hidden="true" /><div className="orbit-ring orbit-inner" aria-hidden="true" />
    <div className="globe-static">
      <img src="/earth-fallback.webp" alt="Illustrated Earth centered on South Asia" width="840" height="840" fetchPriority="high" />
      <span className="static-pin" aria-hidden="true"><i /> Karachi</span>
    </div>
    {supported && started && !reduced && <div className="globe-canvas">
      <SceneBoundary onFailure={() => setReady(false)}><Suspense fallback={null}><GlobeScene visible={visible} setReady={setReady} /></Suspense></SceneBoundary>
    </div>}
    <div className="globe-coordinates"><span>24.8607° N</span><span>67.0011° E</span></div>
  </div>
}

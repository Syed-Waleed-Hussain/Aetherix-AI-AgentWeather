import { useEffect, useRef, useState } from 'react'
import { Link, NavLink, useLocation } from 'react-router-dom'
import { Menu, X } from 'lucide-react'
import { useFeed } from './live'

export const navigation = [
  ['', 'Overview'], ['/forecast', 'Forecast'], ['/alerts', 'Alerts'], ['/reports', 'Report'],
  ['/agents', 'Agents'], ['/models', 'Models'], ['/mlops', 'Monitoring'],
] as const
const REPOSITORY = 'https://github.com/Syed-Waleed-Hussain/Aetherix-AI-AgentWeather'

export function Brand() {
  return <Link className="brand" to="/" aria-label="Aetherix AI home">
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="10.500" /><path className="mark-ground" d="M1.600 13.500C4.700 10.400 7.300 9.400 10 12s5.800 4.200 12.400.500A10.500 10.500 0 0 1 1.600 13.500Z" /><path className="mark-line" d="M1.600 13.500C4.700 10.400 7.300 9.400 10 12s5.800 4.200 12.400.500" /></svg>
    <span>AETHERIX AI</span>
  </Link>
}

export function Header() {
  const { pathname } = useLocation()
  const [open, setOpen] = useState(false)
  const trigger = useRef<HTMLButtonElement>(null)
  useEffect(() => setOpen(false), [pathname])
  useEffect(() => {
    if (!open) return
    function escape(event: KeyboardEvent) {
      if (event.key !== 'Escape') return
      setOpen(false)
      trigger.current?.focus()
    }
    window.addEventListener('keydown', escape)
    return () => window.removeEventListener('keydown', escape)
  }, [open])
  return <header className="site-header">
    <Brand />
    <button className="menu-button" ref={trigger} aria-expanded={open} aria-controls="site-nav" aria-label={open ? 'Close navigation' : 'Open navigation'} onClick={() => setOpen(!open)}>{open ? <X size={22} /> : <Menu size={22} />}</button>
    <nav id="site-nav" aria-label="Main" className={open ? 'is-open' : ''}>{navigation.map(([path, label]) =>
      <NavLink end key={label} to={'/dashboard' + path} onClick={() => setOpen(false)}>{label}</NavLink>)}</nav>
  </header>
}

export function Footer() {
  const feed = useFeed().data
  return <footer className="site-footer">
    <Brand />
    <p>Built by Syed Waleed Hussain as a 10Pearls internship project. Forecasts are experimental and do not replace official warnings from the Pakistan Meteorological Department.</p>
    <p>{(feed?.attribution ?? ['Weather data by OpenWeather (openweathermap.org)', 'Weather and CAMS air-quality estimates by Open-Meteo.com (CC BY 4.0)']).join('. ')}.</p>
    <a href={REPOSITORY}>Source code on GitHub</a>
  </footer>
}

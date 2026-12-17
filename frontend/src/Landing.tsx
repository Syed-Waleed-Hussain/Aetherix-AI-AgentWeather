import { useRef } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowDown, ChevronRight, Crosshair, Globe2, Layers3, RadioTower, ShieldAlert, Workflow } from 'lucide-react'
import { Brand } from './App'
import { RingGauge, TelemetryBars, TerrainWaveArtwork } from './BotanicalVisuals'
import Globe from './Globe'
import { agentKeys, agentNames, archivedRun, metricKeys, metrics, localTime, number, series } from './data'
import { useStoryMotion } from './motion'

const steps = [
  'Loads the validated Karachi model bundle and predicts eight weather and air-quality metrics.',
  'Checks each forecast hour against configured thresholds and consolidates contiguous alert windows.',
  'Builds a weather outlook from predicted values, alert windows and run provenance.',
  'Checks input shift and matured forecast errors, then records whether manual review is warranted.',
]
const temp = series(archivedRun, 'temperature_c')
const humidity = series(archivedRun, 'relative_humidity_percent')
const low = Math.min(...temp.map(row => row.value))
const spread = Math.max(...temp.map(row => row.value)) - low || 1
const sample = temp.map(p => [(p.horizon - 1) / Math.max(1, archivedRun.horizon - 1) * 100, 51 - (p.value - low) / spread * 44])
const trace = sample.map(([x, y], i) => (i === 0 ? 'M' : 'L') + x + ',' + y).join(' ')
const currentHumidity = archivedRun.weather_aqi_inputs.relative_humidity_percent

export default function Landing() {
  const page = useRef<HTMLDivElement>(null)
  useStoryMotion(page)
  return <div className="landing" ref={page}>
    <a className="skip" href="#main">Skip to content</a>
    <header className="site-header"><div className="site-inner">
      <Brand />
      <nav className="site-nav" aria-label="Main navigation"><a href="#intelligence"><span>Intelligence</span></a><a href="#architecture"><span>Architecture</span></a></nav>
      <Link className="button nav-button" to="/dashboard"><Crosshair size={16} /> Dashboard</Link>
    </div></header>
    <main id="main">
      <section className="hero">
        <div className="hero-grid" />
        <div className="hero-aura" aria-hidden="true" />
        <div className="hero-inner">
          <div className="hero-copy">
            <div className="eyebrow" data-hero><span className="signal" /> AGENTIC WEATHER INTELLIGENCE</div>
            <h1 data-hero aria-label="Intelligence Beyond the Forecast.">
              <span className="hero-line"><span>Intelligence</span></span>
              <span className="hero-line"><span>Beyond the</span></span>
              <span className="hero-line"><span><em>Forecast.</em></span></span>
            </h1>
            <p data-hero>Explore 24 hours of archived Karachi predictions across eight signals, with threshold-based alerts and four auditable AI agents.</p>
            <div className="hero-actions" data-hero>
              <a className="button primary" href="#intelligence">Explore Intelligence <ArrowDown size={16} /></a>
              <Link className="button secondary" to="/dashboard">Open Dashboard</Link>
            </div>
          </div>
          <div className="hero-portal-frame">
            <Globe />
          </div>
        </div>
        <div className="hero-strip">
          <span className="hero-coverage"><Globe2 size={15} /> KARACHI, PAKISTAN</span>
          <span><b>08</b> FORECAST METRICS</span><span><b>24H</b> PREDICTIVE HORIZON</span>
          <span><b>04</b> LANGGRAPH AGENTS</span>
          <Link to="/dashboard"><span className="signal amber" /> HISTORICAL DEMO <ChevronRight size={13} /></Link>
        </div>
      </section>
      <section className="story container" id="intelligence" data-story>
        <div className="story-heading" data-reveal><p className="eyebrow"><Activity size={15} /> FORECAST TELEMETRY</p><h2>Intelligence in motion.</h2><p>Follow the archived Karachi temperature forecast from one hour ahead to the end of the 24-hour prediction window.</p></div>
        <div className="signal-bento" data-reveal>
          <div className="signal-story">
            <div className="signal-text">
              <div className="signal-chip-row"><span className="chip amber-chip">HISTORICAL</span><span className="signal-caption">{localTime(temp[0]?.valid_at_utc)}</span></div>
              <h3>Karachi temperature</h3>
              <strong>{number('temperature_c', temp[0]?.value)}<small> °C</small></strong>
              <p>First forecast hour</p>
              <Link to="/dashboard/forecast">Inspect hourly forecast <ChevronRight size={15} /></Link>
            </div>
            <div className="signal-trace" role="img" aria-label="Archived temperature series. Full figures are available in Forecast Intelligence.">
              <TerrainWaveArtwork />
              <div className="trace-grid" aria-hidden="true" />
              <svg viewBox="0 0 100 58" preserveAspectRatio="none" aria-hidden="true">
                <defs>
                  <linearGradient id="trace-fill" x2="0" y2="1">
                    <stop stopColor="#50ddff" stopOpacity=".38" />
                    <stop offset=".65" stopColor="#5894ff" stopOpacity=".14" />
                    <stop offset="1" stopColor="#5894ff" stopOpacity="0" />
                  </linearGradient>
                  <linearGradient id="trace-stroke" x1="0" y1="0" x2="1" y2="0">
                    <stop offset="0%" stopColor="#50ddff" />
                    <stop offset="100%" stopColor="#5894ff" />
                  </linearGradient>
                </defs>
                <path d={trace + ' L100,58 L0,58 Z'} fill="url(#trace-fill)" />
                <path d={trace} fill="none" stroke="url(#trace-stroke)" strokeWidth="2.2" vectorEffect="non-scaling-stroke" />
              </svg>
              <div className="trace-labels"><span>{localTime(temp[0]?.valid_at_utc, true)}</span><span>{localTime(temp.at(-1)?.valid_at_utc, true)} PKT</span></div>
            </div>
          </div>
          <aside className="signal-side-bento">
            <div className="bento-mini-card">
              <span className="bento-mini-label">RELATIVE HUMIDITY</span>
              <RingGauge value={currentHumidity} max={100} label="Relative humidity" unit="%" sublabel="Issue hour" />
            </div>
            <div className="bento-mini-card">
              <span className="bento-mini-label">FIRST 12 HOURS</span>
              <TelemetryBars temperature={temp} humidity={humidity} horizon={archivedRun.horizon} />
            </div>
          </aside>
        </div>
        <div className="story-metrics" data-reveal>{metricKeys.map(key => <div key={key}><i style={{ background: metrics[key][3] }} />{metrics[key][0]}<small>{metrics[key][1]}</small></div>)}</div>
        <div className="story-horizon" data-reveal><span><b data-count="24">24</b> h</span><div><h3>One issue time. Twenty-four forecast hours.</h3><p>Every forecast point keeps its Karachi valid time, UTC timestamp and model provenance.</p></div></div>
      </section>
      <section className="story container agent-story" id="architecture" data-story>
        <div className="story-heading" data-reveal><p className="eyebrow"><Workflow size={15} /> LANGGRAPH ARCHITECTURE</p><h2>Four agents. One audit trail.</h2><p>Each forecast passes through the same four-node workflow. Local runs record node outcomes in SQLite.</p></div>
        <ol className="story-steps"><i data-progress aria-hidden="true" />{agentKeys.map((key, index) => <li data-reveal key={key}><span className="step-point" /><div><span className="step-index">STEP 0{index + 1}</span><h3>{agentNames[key]}</h3><p>{steps[index]}</p></div></li>)}</ol>
      </section>
      <section className="story container final-story" data-story>
        <article data-reveal><span className="card-index">01</span><ShieldAlert /><h3>Predictive alerts</h3><p>Inspect the threshold, predicted peak and specific window for each hazard, with precautions tailored to the audience.</p><Link to="/dashboard/alerts">Explore alerts <ChevronRight size={15} /></Link></article>
        <article data-reveal><span className="card-index">02</span><Layers3 /><h3>Model intelligence</h3><p>See which models produced each forecast and compare temperature errors within matched holdout cohorts.</p><Link to="/dashboard/models">Explore evaluations <ChevronRight size={15} /></Link></article>
        <article data-reveal><span className="card-index">03</span><RadioTower /><h3>Monitoring architecture</h3><p>Review recorded drift evidence, data lineage, verification status and decisions from the training gate.</p><Link to="/dashboard/mlops">Explore monitoring <ChevronRight size={15} /></Link></article>
      </section>
    </main>
    <footer className="site-footer"><div className="site-inner"><Brand /><p>Karachi weather and air-quality intelligence</p><Link to="/dashboard">Open workspace <ChevronRight size={15} /></Link></div></footer>
  </div>
}

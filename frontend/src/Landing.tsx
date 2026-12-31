import { useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Activity, ArrowUpRight, ChevronLeft, ChevronRight, Droplets, History, MapPin, Moon, Sun, Wind, Layers3, RadioTower, ShieldAlert, Workflow } from 'lucide-react'
import { Brand } from './App'
import { RingGauge, TelemetryBars, TerrainWaveArtwork } from './BotanicalVisuals'
import Globe from './Globe'
import { agentKeys, agentNames, archivedRun, metricKeys, metrics, localTime, number, series, type Run } from './data'
import { dataFacts, statusLabels, useFeed } from './live'
import { useStoryMotion } from './motion'

const steps = [
  'Loads the validated Karachi model bundle and predicts eight weather and air-quality metrics.',
  'Checks each forecast hour against configured thresholds and consolidates contiguous alert windows.',
  'Builds a weather outlook from predicted values, alert windows and run provenance.',
  'Checks input shift and matured forecast errors, then records whether manual review is warranted.',
]
function curveOf(run: Run) {
  const temp = series(run, 'temperature_c')
  const low = Math.min(...temp.map(row => row.value))
  const spread = Math.max(...temp.map(row => row.value)) - low || 1
  const sample = temp.map(p => [(p.horizon - 1) / Math.max(1, run.horizon - 1) * 100, 51 - (p.value - low) / spread * 44])
  return { temp, low, sample }
}

function ForecastScene({ run }: { run: Run }) {
  const { temp, low, sample } = useMemo(() => curveOf(run), [run])
  const [picked, setHour] = useState<number>()
  // A live forecast opens on its next hour. The archive keeps its midday view.
  const next = temp.findIndex(row => Date.parse(row.valid_at_utc) >= Date.now())
  const hour = picked ?? (run.mode === 'current' && next >= 0 ? next : 15)
  const point = temp[hour]
  const details = [
    ['relative_humidity_percent', Droplets],
    ['wind_speed_kmh', Wind],
    ['us_aqi', Activity],
  ] as const
  const stride = 3
  const offset = hour % stride
  const slots = temp.filter((_, index) => index % stride === offset)
  const x = (i: number) => ((i - offset) / stride + .5) * 100 / slots.length
  const curve = sample.map(([, y], i) => (i ? 'L' : 'M') + x(i) + ',' + y).join(' ')
  return <section className="coast" aria-label="Karachi weather forecast">
    <img className="coast-image" src="/karachi-coast.webp" alt="" fetchPriority="high" />
    <div className="coast-content">
      <header className="coast-header">
        <Brand />
        <nav aria-label="Main navigation">
          <a href="#intelligence">Intelligence</a>
          <a href="#architecture">Architecture</a>
          <Link to="/dashboard/alerts">Alerts</Link>
          <Link to="/dashboard/reports">AI reports</Link>
        </nav>
        <Link className="coast-open" to="/dashboard">Open Dashboard <ArrowUpRight size={17} /></Link>
      </header>
      <div className="coast-summary" aria-live="polite" aria-atomic="true">
        <div className="coast-city" data-hero>
          <span className="archive-pill"><History size={15} /> {run.mode === 'current' ? statusLabels[run.data_status] : 'Historical forecast'}</span>
          <h1><MapPin aria-hidden="true" /> Karachi, Pakistan</h1>
          <div className="coast-reading">{number('temperature_c', point.value)}<span>°C</span></div>
          <time dateTime={point.valid_at_utc}>{localTime(point.valid_at_utc)}</time>
          <p className="coast-provenance">Generated {localTime(run.completed_at_utc)} · {dataFacts(run)[3][1]}</p>
          <p>High {number('temperature_c', Math.max(...temp.map(row => row.value)))}° <span /> Low {number('temperature_c', low)}°</p>
        </div>
        <dl className="coast-details" data-hero>
          {details.map(([key, Icon]) => {
            const value = series(run, key).find(row => row.horizon === point.horizon)?.value
            return <div key={key}>
              <dt><Icon size={23} strokeWidth={1.6} />{metrics[key][0]}</dt>
              <dd>{number(key, value)} <small>{metrics[key][1]}</small></dd>
            </div>
          })}
        </dl>
      </div>
      <section className="coast-hours" data-hero aria-label="Hourly temperature">
        <div className="hours-head">
          <h2>Hourly forecast</h2>
          <Link to="/dashboard/forecast">Full forecast <ChevronRight size={16} /></Link>
          <button type="button" aria-label="Previous hour" disabled={!hour} onClick={() => setHour(hour - 1)}><ChevronLeft size={17} /></button>
          <button type="button" aria-label="Next hour" disabled={hour === temp.length - 1} onClick={() => setHour(hour + 1)}><ChevronRight size={17} /></button>
        </div>
        <div className="hours-grid">
          <svg viewBox="0 0 100 58" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id="coast-fill" x2="0" y2="1">
              <stop stopColor="#97edff" stopOpacity=".34" />
              <stop offset="1" stopColor="#97edff" stopOpacity="0" />
            </linearGradient></defs>
            <path d={curve + ' L' + x(temp.length - 1) + ',58 L' + x(0) + ',58 Z'} fill="url(#coast-fill)" />
            <path d={curve} fill="none" stroke="#b7f3ff" strokeWidth="2" vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
          </svg>
          {slots.map((row, index) => {
            const i = offset + index * stride
            const clock = localTime(row.valid_at_utc, true)
            const hourOfDay = Number(clock.slice(0, 2))
            const Icon = hourOfDay < 6 || hourOfDay >= 18 ? Moon : Sun
            return <button key={row.horizon} type="button" aria-pressed={i === hour} onClick={() => setHour(i)}>
              <span>{clock}</span>
              <strong><Icon aria-hidden="true" size={19} />{number('temperature_c', row.value)}°</strong>
              <i aria-hidden="true" style={{ top: 'calc(var(--labels) + ' + sample[i][1] / 58 + ' * var(--curve))' }} />
            </button>
          })}
        </div>
      </section>
    </div>
  </section>
}

export default function Landing() {
  const page = useRef<HTMLDivElement>(null)
  useStoryMotion(page)
  const run = useFeed().data?.run ?? archivedRun
  const { temp, sample } = useMemo(() => curveOf(run), [run])
  const humidity = series(run, 'relative_humidity_percent')
  const trace = sample.map(([x, y], i) => (i === 0 ? 'M' : 'L') + x + ',' + y).join(' ')
  return <div className="landing" ref={page}>
    <a className="skip" href="#main">Skip to content</a>
    <main id="main">
      <ForecastScene run={run} />
      <section className="story container" id="intelligence" data-story>
        <div className="earth-intro">
          <div className="story-heading" data-reveal>
            <p className="eyebrow"><Activity size={15} /> WEATHER INTELLIGENCE</p>
            <h2>Intelligence Beyond the Forecast.</h2>
            <p>Explore eight weather and air quality signals for Karachi. Follow the temperature curve, review alert windows and see how four AI agents produced the outlook.</p>
            <Link className="button secondary" to="/dashboard/agents">Explore agent operations <ArrowUpRight size={16} /></Link>
          </div>
          <Globe />
        </div>
        <div className="signal-bento" data-reveal>
          <div className="signal-story">
            <div className="signal-text">
              <div className="signal-chip-row"><span className={'chip ' + (['current', 'modeled_inputs'].includes(run.data_status) ? '' : 'amber-chip')}>{statusLabels[run.data_status]}</span><span className="signal-caption">{localTime(temp[0]?.valid_at_utc)}</span></div>
              <h3>Karachi temperature</h3>
              <strong>{number('temperature_c', temp[0]?.value)}<small> °C</small></strong>
              <p>First forecast hour</p>
              <Link to="/dashboard/forecast">Inspect hourly forecast <ChevronRight size={15} /></Link>
            </div>
            <div className="signal-trace" role="img" aria-label="Forecast temperature series. Full figures are available in Forecast Intelligence.">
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
              <RingGauge value={run.weather_aqi_inputs.relative_humidity_percent} max={100} label="Relative humidity" unit="%" sublabel="Issue hour" />
            </div>
            <div className="bento-mini-card">
              <span className="bento-mini-label">FIRST 12 HOURS</span>
              <TelemetryBars temperature={temp} humidity={humidity} horizon={run.horizon} />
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

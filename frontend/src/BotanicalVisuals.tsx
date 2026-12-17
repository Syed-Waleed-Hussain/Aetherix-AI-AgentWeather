import { number, type Prediction } from './data'
import { useId } from 'react'

/**
 * Circular atmospheric mountain & foliage portal inspired by the bento diorama UI.
 * Used as an atmospheric visual anchor in Overview and Landing.
 */
export function AtmosphericLandscape({
  temperature,
  humidity,
  aqi,
  label = 'KARACHI BASIN',
}: {
  temperature?: number | null
  humidity?: number | null
  aqi?: number | null
  label?: string
}) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '')
  return (
    <div className="portal-diorama" aria-hidden="true">
      <svg viewBox="0 0 320 320" className="portal-svg">
        <defs>
          <clipPath id={'clip-' + uid}>
            <circle cx="160" cy="160" r="136" />
          </clipPath>
          <linearGradient id={'sky-' + uid} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#dffaff" />
            <stop offset="48%" stopColor="#71c2ff" />
            <stop offset="100%" stopColor="#1b2842" />
          </linearGradient>
          <linearGradient id={'mtn-far-' + uid} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#41536d" />
            <stop offset="100%" stopColor="#1c2842" />
          </linearGradient>
          <linearGradient id={'mtn-mid-' + uid} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#4285c3" />
            <stop offset="55%" stopColor="#234c84" />
            <stop offset="100%" stopColor="#17203a" />
          </linearGradient>
          <linearGradient id={'mtn-near-' + uid} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#266998" />
            <stop offset="45%" stopColor="#17365e" />
            <stop offset="100%" stopColor="#101e35" />
          </linearGradient>
          <linearGradient id={'arc-sage-' + uid} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#50ddff" />
            <stop offset="100%" stopColor="#5894ff" />
          </linearGradient>
        </defs>

        {/* Outer sculpted bezel & telemetry ticks */}
        <circle cx="160" cy="160" r="152" fill="none" stroke="rgba(145, 185, 239, 0.14)" strokeWidth="1" strokeDasharray="2 7" />
        <circle cx="160" cy="160" r="144" fill="none" stroke="rgba(145, 185, 239, 0.22)" strokeWidth="2.5" />
        <path d="M 38 92 A 144 144 0 0 1 112 24" fill="none" stroke="#50ddff" strokeWidth="4" strokeLinecap="round" />
        <path d="M 218 28 A 144 144 0 0 1 286 102" fill="none" stroke="#5894ff" strokeWidth="4" strokeLinecap="round" />
        <rect x="148" y="10" width="24" height="7" rx="3.5" fill="#5894ff" />
        <rect x="11" y="148" width="7" height="24" rx="3.5" fill="#50ddff" />
        <rect x="302" y="148" width="7" height="24" rx="3.5" fill="#ffc574" />

        {/* Clipped interior diorama */}
        <g clipPath={'url(#clip-' + uid + ')'}>
          <rect x="20" y="20" width="280" height="280" fill={'url(#sky-' + uid + ')'} />
          {/* Soft sun / mist halo */}
          <circle cx="164" cy="96" r="56" fill="rgba(242, 247, 255, 0.35)" />
          {/* Distant peaks */}
          <path d="M18 192 L64 128 L108 164 L158 104 L212 152 L262 118 L306 184 L306 300 L18 300 Z" fill={'url(#mtn-far-' + uid + ')'} />
          {/* Mist band */}
          <path d="M20 176 Q 92 154, 160 172 T 300 166 L300 220 L20 220 Z" fill="rgba(232, 238, 255, 0.24)" />
          {/* Mid warm ridge */}
          <path d="M16 218 L78 156 L138 198 L194 148 L254 196 L306 168 L306 300 L16 300 Z" fill={'url(#mtn-mid-' + uid + ')'} />
          {/* Near sunlit ridge */}
          <path d="M18 242 L94 188 L160 228 L232 184 L304 236 L304 302 L18 302 Z" fill={'url(#mtn-near-' + uid + ')'} />
          {/* Botanical / pine & coastal foliage rim */}
          <g fill="#11213b">
            <path d="M40 278 L48 242 L56 278 Z M56 280 L66 232 L76 280 Z M74 282 L84 244 L94 282 Z M96 286 L106 238 L116 286 Z M118 288 L128 248 L138 288 Z M142 292 L152 244 L162 292 Z M164 290 L174 240 L184 290 Z M188 288 L198 246 L208 288 Z M212 284 L222 234 L232 284 Z M234 280 L244 242 L254 280 Z M256 276 L266 236 L276 276 Z" />
          </g>
          <g fill="#23415b">
            <circle cx="52" cy="248" r="14" />
            <circle cx="80" cy="264" r="12" />
            <circle cx="242" cy="260" r="13" />
            <circle cx="268" cy="244" r="15" />
          </g>
          <circle cx="116" cy="276" r="9" fill="#d99b58" opacity="0.88" />
          <circle cx="206" cy="272" r="11" fill="#5894ff" opacity="0.9" />
          <circle cx="160" cy="282" r="8" fill="#50ddff" opacity="0.8" />
        </g>

        {/* Subtle inner ring */}
        <circle cx="160" cy="160" r="136" fill="none" stroke="rgba(9, 17, 43, 0.72)" strokeWidth="4" />
      </svg>

      <div className="portal-hud">
        <span className="portal-kicker">{label}</span>
        {temperature != null && (
          <strong className="portal-temp">
            {temperature.toFixed(1)}
            <small>°C</small>
          </strong>
        )}
        <div className="portal-pills">
          {humidity != null && <span>RH {Math.round(humidity)}%</span>}
          {aqi != null && <span>AQI {Math.round(aqi)}</span>}
        </div>
      </div>
    </div>
  )
}

/**
 * Saved issue-hour gauge. Missing values leave the track empty.
 */
export function RingGauge({
  value,
  max,
  label,
  unit,
  sublabel,
}: {
  value: number | null | undefined
  max: number
  label: string
  unit?: string
  sublabel?: string
}) {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '')
  const ratio = Math.max(0, Math.min(1, (value ?? 0) / Math.max(max, 1)))
  const radius = 44
  const circumference = 2 * Math.PI * radius
  const dash = circumference * ratio

  return (
    <div className="ring-gauge">
      <svg viewBox="0 0 116 116" className="ring-svg" aria-hidden="true">
        <defs>
          <linearGradient id={'ring-' + uid} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor="#50ddff" />
            <stop offset="55%" stopColor="#b5a6ff" />
            <stop offset="100%" stopColor="#5894ff" />
          </linearGradient>
        </defs>
        <circle cx="58" cy="58" r={radius} fill="none" stroke="rgba(145, 185, 239, 0.12)" strokeWidth="10" />
        <circle cx="58" cy="58" r={33} fill="none" stroke="rgba(145, 185, 239, 0.08)" strokeWidth="1.5" strokeDasharray="2 4" />
        <circle
          cx="58"
          cy="58"
          r={radius}
          fill="none"
          stroke={'url(#ring-' + uid + ')'}
          strokeWidth="10"
          strokeLinecap={dash ? "round" : "butt"}
          strokeDasharray={`${dash} ${circumference}`}
          transform="rotate(-90 58 58)"
        />
      </svg>
      <div className="ring-center">
        <strong>{value == null ? '—' : Number.isInteger(value) ? value : value.toFixed(1)}</strong>
        {unit && <small>{unit}</small>}
      </div>
      <div className="ring-meta">
        <span>{label}</span>
        {sublabel && <small>{sublabel}</small>}
      </div>
    </div>
  )
}

export function TelemetryBars({ temperature, humidity, horizon }: {
  temperature: Prediction[]; humidity: Prediction[]; horizon: number
}) {
  const hours = Math.min(12, horizon)
  const temps = new Map(temperature.map(row => [row.horizon, row.value]))
  const moisture = new Map(humidity.map(row => [row.horizon, row.value]))
  const values = temperature.filter(row => row.horizon <= hours).map(row => row.value)
  if (!values.length) return <p className="empty">Temperature profile unavailable.</p>
  const low = Math.floor(Math.min(...values)) - 1
  const high = Math.ceil(Math.max(...values)) + 1
  return <>
    <div className="telemetry-bars" style={{ gridTemplateColumns: 'repeat(' + hours + ', minmax(0, 1fr))' }}>
      {Array.from({ length: hours }, (_, index) => {
        const hour = index + 1
        const temp = temps.get(hour)
        const rh = moisture.get(hour)
        const label = '+' + hour + ' h · ' + number('temperature_c', temp) + ' °C · ' + number('relative_humidity_percent', rh) + '% RH'
        return <div className="tbar-col" key={hour} title={label} role="img" aria-label={label}>
          <div className="tbar-track">
            <div className="tbar-fill" style={{ height: (temp == null ? 0 : (temp - low) / (high - low) * 100) + '%' }} />
            <div className="tbar-sand" style={{ height: (rh ?? 0) + '%' }} />
          </div>
          <span className="tbar-idx">+{hour}</span>
        </div>
      })}
    </div>
    <p className="bento-caption"><span>Temp {low}–{high} °C</span> · <span>Humidity 0–100%</span></p>
  </>
}

/**
 * Layered organic wave & botanical terrain silhouette for section backdrops.
 */
export function TerrainWaveArtwork() {
  const uid = useId().replace(/[^a-zA-Z0-9]/g, '')
  return (
    <svg viewBox="0 0 800 180" preserveAspectRatio="none" className="terrain-wave-svg" aria-hidden="true">
      <defs>
        <linearGradient id={'wave-sage-' + uid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#50ddff" stopOpacity="0.32" />
          <stop offset="100%" stopColor="#50ddff" stopOpacity="0.02" />
        </linearGradient>
        <linearGradient id={'wave-sand-' + uid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#5894ff" stopOpacity="0.28" />
          <stop offset="100%" stopColor="#5894ff" stopOpacity="0.02" />
        </linearGradient>
      </defs>
      <path
        d="M0,120 C120,60 210,145 340,95 C460,48 560,130 690,78 C740,58 775,85 800,96 L800,180 L0,180 Z"
        fill={'url(#wave-sage-' + uid + ')'}
      />
      <path
        d="M0,138 C150,90 250,152 390,112 C520,76 630,146 800,104 L800,180 L0,180 Z"
        fill={'url(#wave-sand-' + uid + ')'}
      />
      <path
        d="M0,120 C120,60 210,145 340,95 C460,48 560,130 690,78 C740,58 775,85 800,96"
        fill="none"
        stroke="rgba(80, 221, 255, 0.48)"
        strokeWidth="1.5"
      />
    </svg>
  )
}

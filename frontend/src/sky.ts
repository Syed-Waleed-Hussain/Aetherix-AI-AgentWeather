const RAD = Math.PI / 180
const KARACHI = { lat: 24.86, lon: 67.01 }

/** Solar elevation in degrees over Karachi (low-precision almanac formula, good to about 0.1°). */
export function sunElevation(time: number): number {
  const days = time / 86_400_000 - 10957.5
  const anomaly = (357.529 + 0.98560028 * days) * RAD
  const longitude = (280.459 + 0.98564736 * days + 1.915 * Math.sin(anomaly) + 0.02 * Math.sin(2 * anomaly)) * RAD
  const tilt = 23.439 * RAD
  const declination = Math.asin(Math.sin(tilt) * Math.sin(longitude))
  const ascension = Math.atan2(Math.cos(tilt) * Math.sin(longitude), Math.cos(longitude))
  const hourAngle = (((18.697374558 + 24.06570982441908 * days) % 24) * 15 + KARACHI.lon) * RAD - ascension
  const lat = KARACHI.lat * RAD
  return Math.asin(Math.sin(lat) * Math.sin(declination) + Math.cos(lat) * Math.cos(declination) * Math.cos(hourAngle)) / RAD
}

const ramp: [number, [number, number, number]][] = [
  [-14, [29, 49, 84]], [-5, [66, 66, 100]], [0, [138, 90, 82]], [9, [43, 102, 138]], [40, [40, 112, 150]],
]
/** Sky color for a solar elevation: night, dusk, horizon glow, day. */
export function skyColor(elevation: number): string {
  const next = ramp.findIndex(([at]) => elevation < at)
  if (next === 0) return `rgb(${ramp[0][1].join(' ')})`
  if (next < 0) return `rgb(${ramp[ramp.length - 1][1].join(' ')})`
  const [[from, a], [to, b]] = [ramp[next - 1], ramp[next]]
  const mix = (elevation - from) / (to - from)
  return `rgb(${a.map((value, i) => Math.round(value + (b[i] - value) * mix)).join(' ')})`
}

/** Sunrise and sunset times inside a window, found to the minute. */
export function sunEvents(start: number, end: number): { time: number; kind: 'Sunrise' | 'Sunset' }[] {
  const events: { time: number; kind: 'Sunrise' | 'Sunset' }[] = []
  let before = sunElevation(start) + 0.833
  for (let time = start + 60_000; time <= end; time += 60_000) {
    const now = sunElevation(time) + 0.833
    if (before < 0 !== now < 0) events.push({ time, kind: now > before ? 'Sunrise' : 'Sunset' })
    before = now
  }
  return events
}

import { Link } from 'react-router-dom'
import { archivedRun, localTime, metricKeys, metrics, number, series } from './data'
import { dataFacts, sourceName, useFeed } from './live'
import { ErrorByHour } from './ErrorByHour'
import SkyBand, { HourReadout, usePickedHour } from './SkyBand'
import { AgentTrace, Freshness } from './ViewParts'

export default function Landing() {
  const feed = useFeed()
  const run = feed.data?.run ?? archivedRun
  const { index, point, setPicked } = usePickedHour(run)
  const inputs = metricKeys.filter(key => run.weather_aqi_inputs[key] != null)
  return <main id="main" className="landing">
    <section className="hero" aria-label="Karachi weather forecast">
      <div className="hero-copy">
        <h1>Karachi’s next 24 hours, hour by hour</h1>
        <p>Eight weather and air-quality measures, forecast again every hour by trained models and explained by four AI agents.</p>
      </div>
      {feed.isLoading ? <div className="hero-wait" role="status"><span className="quiet">Loading the latest forecast…</span></div> : <>
        <SkyBand run={run} index={index} onPick={setPicked} height={600} top={.58} bottom={.78} />
        <div className="hero-foot">
          <div className="hero-hour" aria-live="polite">
            <time dateTime={point.valid_at_utc}>{localTime(point.valid_at_utc)}</time>
            <strong>{number('temperature_c', point.value)}<small> °C</small></strong>
            <Freshness run={run} />
          </div>
          <HourReadout run={run} index={index} />
          <Link className="button" to="/dashboard">Open the dashboard</Link>
        </div>
      </>}
    </section>

    <section className="land-row">
      <div><h2>What the forecast starts from</h2>
        <p>Each run reads the conditions for the issue hour. Temperature, humidity and wind come from OpenWeather. Rain, UV and air quality are model estimates from Open-Meteo, not readings from a station.</p>
        <p className="quiet">{dataFacts(run)[3][1]}. Input time {localTime(run.issue_utc)}.</p></div>
      <div className="table-wrap"><table>
        <thead><tr><th>Measure</th><th className="numeric">At issue</th><th className="numeric">Next 24 hours</th><th>Source</th></tr></thead>
        <tbody>{inputs.map(key => {
          const values = series(run, key).map(row => row.value)
          return <tr key={key}><td>{metrics[key][0]}</td><td className="numeric">{number(key, run.weather_aqi_inputs[key])} {metrics[key][1]}</td>
            <td className="numeric">{key === 'wind_direction_degrees' ? 'See forecast' : number(key, Math.min(...values)) + ' to ' + number(key, Math.max(...values))}</td>
            <td>{sourceName(run.model_provenance.sources[key] ?? run.model_provenance.sources.air_quality_source)}</td></tr>
        })}</tbody>
      </table></div>
    </section>

    <section className="land-row">
      <div><h2>Four agents, one recorded run</h2>
        <p>LangGraph runs the agents in this order. Each bar shows when an agent really started and finished in the run above.</p>
        <p>The report is written by a Groq language model. A check rejects any figure that is not in the forecast, and a fixed template takes over if that happens.</p>
        <Link to="/dashboard/agents">See the full run log</Link></div>
      <AgentTrace run={run} />
    </section>

    <section className="land-row">
      <div><h2>Where the models help, and where they don’t</h2>
        <p>The chart shows average temperature error on hours the models had never seen. The baseline repeats the value from 24 hours earlier.</p>
        <p>The models are clearly better for the first few hours. After that, the baseline is hard to beat. High humidity is a known weak spot: in testing, the 1-hour forecast caught 146 of 211 very humid hours and the 24-hour forecast caught none.</p>
        <Link to="/dashboard/models">Compare the models</Link></div>
      <ErrorByHour cohort="LSTM" height={300} />
    </section>
  </main>
}

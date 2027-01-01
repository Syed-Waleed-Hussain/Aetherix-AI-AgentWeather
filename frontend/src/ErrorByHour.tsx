import LineChart from './LineChart'
import { archivedEvaluation, type Cohort, type Score } from './data'

const hours = Array.from({ length: 24 }, (_, i) => i + 1)
const families: [string, string, (name: string) => boolean][] = [
  ['Ridge or random forest', 'var(--s1)', name => name.startsWith('ridge') || name === 'random_forest'],
  ['Baseline', 'var(--s2)', name => name === 'seasonal_naive'],
  ['SARIMAX', 'var(--s3)', name => name.includes('sarimax')],
  ['LSTM', 'var(--s4)', name => name.includes('lstm')],
]

/** Test-set temperature error for each model family at every forecast hour. */
export function ErrorByHour({ cohort, measure = 'mae', height }: { cohort: Cohort; measure?: 'mae' | 'rmse' | 'r2'; height?: number }) {
  const scores = hours.map(hour => archivedEvaluation(cohort, hour).scores)
  const find = (rows: Score[], test: (name: string) => boolean) => rows.find(row => test(row.model))?.[measure] ?? null
  const lines = families.map(([name, color, test]) => ({ name, color, values: scores.map(rows => find(rows, test)) })).filter(line => line.values.some(value => value != null))
  const names = { mae: 'Mean absolute error', rmse: 'Root mean squared error', r2: 'R²' }
  return <LineChart label={`${names[measure]} of temperature forecasts by hours ahead`} lines={lines} digits={3} height={height}
    unit={measure === 'r2' ? '' : '°C'} min={measure === 'r2' ? undefined : 0}
    ticks={hours.map(hour => '+' + hour + ' h')} titles={hours.map(hour => hour + (hour === 1 ? ' hour' : ' hours') + ' ahead')} />
}

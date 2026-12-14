import { ApiError, api } from '../api'
import { Alert, Card, Spinner } from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { EvalRunner } from './performance/EvalRunner'
import { FigureGallery } from './performance/FigureGallery'
import { Report } from './performance/Report'

/**
 * Shown when the backend answers 503: metrics.json has not been generated yet.
 * @param {{ message: string, onFinished: () => void }} props
 */
function MissingMetrics({ message, onFinished }) {
  return (
    <Card title="Metrics not generated yet" className="empty-card">
      <p className="muted">
        {message}. Run <code>python run_evaluation.py</code> in the project root, or start it from here (runs in the
        background on the server).
      </p>
      <EvalRunner onFinished={onFinished} />
    </Card>
  )
}

/**
 * Loading / missing / error / report states of the metrics section.
 * @param {{ metrics: import('../hooks/useAsync').AsyncState<import('../types').Metrics> }} props
 */
function MetricsSection({ metrics }) {
  const { data, error, loading, reload } = metrics
  if (loading && !data) return <Spinner label="Loading metrics..." />
  if (error instanceof ApiError && error.status === 503) return <MissingMetrics message={error.message} onFinished={reload} />
  if (error) {
    return (
      <Alert kind="error">
        {error.message}{' '}
        <button type="button" className="btn btn-ghost" onClick={reload}>
          Retry
        </button>
      </Alert>
    )
  }
  if (!data) return null
  // key: a re-run evaluation resets the threshold slider to the new EER threshold
  return <Report key={data.generated_at} m={data} reload={reload} />
}

/** Evaluation report (metrics.json) and the static figure PNGs. */
export default function Performance() {
  const metrics = useAsync(api.performance)
  const figures = useAsync(api.figures)

  return (
    <div className="page">
      <div className="page-head">
        <h1>Performance & ROC</h1>
        <p className="muted">
          Evaluation of the detector and the eigenface recognizer on the held-out test split (output/eval/metrics.json).
        </p>
      </div>
      <MetricsSection metrics={metrics} />

      <Card title="Static figures" subtitle="PNG files written by run_detection.py, run_pca.py and run_evaluation.py">
        {figures.loading && <Spinner />}
        {figures.error && <Alert kind="error">{figures.error.message}</Alert>}
        {figures.data && <FigureGallery figures={figures.data.figures} />}
      </Card>
    </div>
  )
}

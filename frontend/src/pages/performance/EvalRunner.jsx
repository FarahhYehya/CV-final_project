import { Spinner } from '../../components/ui'
import { useEvaluationJob } from '../../hooks/useEvaluationJob'

/**
 * Button that starts run_evaluation.py on the server and shows its progress / error.
 * @param {{ onFinished: () => void, compact?: boolean }} props
 */
export function EvalRunner({ onFinished, compact = false }) {
  const { status, running, start } = useEvaluationJob(onFinished)
  const idleLabel = compact ? 'Re-run evaluation' : 'Run evaluation'

  return (
    <div className={compact ? 'row gap' : 'stack'}>
      <div className="row gap">
        <button type="button" className="btn" onClick={start} disabled={running}>
          {running ? 'Running evaluation...' : idleLabel}
        </button>
        {running && <Spinner label={`started ${status?.started_at ?? ''}`} />}
      </div>
      {status?.status === 'error' && <pre className="pre pre-error">{status.error}</pre>}
    </div>
  )
}

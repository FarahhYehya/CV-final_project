import { Spinner } from '../../components/ui'
import { useEvaluationJob } from '../../hooks/useEvaluationJob'

/**
 * Button that starts run_evaluation.py on the server and shows its progress / error.
 * @param {{ onFinished: () => void }} props
 */
export function EvalRunner({ onFinished }) {
  const { status, running, start } = useEvaluationJob(onFinished)

  return (
    <div className="stack">
      <div className="row gap">
        <button type="button" className="btn" onClick={start} disabled={running}>
          {running ? 'Running evaluation...' : 'Run evaluation'}
        </button>
        {running && <Spinner label={`started ${status?.started_at ?? ''}`} />}
      </div>
      {status?.status === 'error' && <pre className="pre pre-error">{status.error}</pre>}
    </div>
  )
}

import { Badge } from '../../components/ui'
import { num } from '../../lib/format'

/** @typedef {import('../../types').RecognizeResult} RecognizeResult */

/**
 * Correct / wrong / rejected badge when the true person is known (dataset photos).
 * @param {{ res: RecognizeResult, unknown: boolean }} props
 */
function TruthBadge({ res, unknown }) {
  if (unknown) return <Badge kind="bad">rejected</Badge>
  if (res.predicted_subject === res.true_subject) return <Badge kind="good">correct</Badge>
  return <Badge kind="bad">wrong</Badge>
}

/**
 * Big banner: who the face is (or "unknown"), its distance vs the threshold, and the truth.
 * @param {{ res: RecognizeResult, threshold: number | null, unknown: boolean }} props
 */
export function Verdict({ res, threshold, unknown }) {
  return (
    <div className={`verdict ${unknown ? 'verdict-unknown' : 'verdict-known'}`}>
      <div>
        <div className="verdict-label">{unknown ? 'Unknown person' : 'Identified as'}</div>
        <div className="verdict-value">{unknown ? `nearest: ${res.predicted_subject}` : res.predicted_subject}</div>
      </div>
      <div className="verdict-side">
        <div>
          distance <strong>{num(res.distance, 2)}</strong>
          {threshold !== null && ` ${unknown ? '>' : '≤'} ${threshold.toFixed(1)}`}
        </div>
        {res.true_subject && (
          <div>
            true person <strong>{res.true_subject}</strong> <TruthBadge res={res} unknown={unknown} />
          </div>
        )}
      </div>
    </div>
  )
}

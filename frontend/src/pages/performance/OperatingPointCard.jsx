import { Card } from '../../components/ui'
import { confusionCounts } from '../../lib/charts'
import { count, num, pct } from '../../lib/format'

/** @typedef {import('../../lib/charts').ThresholdPoint} ThresholdPoint */

/**
 * Rates and pair counts at the operating point.
 * @param {{ op: ThresholdPoint, nGenuine: number, nImpostor: number }} props
 */
function OperatingTable({ op, nGenuine, nImpostor }) {
  const c = confusionCounts(op, nGenuine, nImpostor)
  return (
    <table className="table op-table">
      <tbody>
        <tr><td>ROC threshold used</td><td>{num(op.threshold, 3)}</td></tr>
        <tr><td>True positive rate</td><td><strong>{pct(op.tpr, 2)}</strong></td></tr>
        <tr><td>False positive rate</td><td><strong>{pct(op.fpr, 2)}</strong></td></tr>
        <tr><td>TP (genuine accepted)</td><td>{count(c.tp)}</td></tr>
        <tr><td>FN (genuine rejected)</td><td>{count(c.fn)}</td></tr>
        <tr><td>FP (impostor accepted)</td><td>{count(c.fp)}</td></tr>
        <tr><td>TN (impostor rejected)</td><td>{count(c.tn)}</td></tr>
      </tbody>
    </table>
  )
}

/**
 * Threshold slider (range = ROC thresholds) with the resulting TPR / FPR / counts.
 * @param {object} props
 * @param {import('../../types').Metrics} props.m
 * @param {ThresholdPoint | null} props.op
 * @param {number} props.threshold
 * @param {{ min: number, max: number }} props.range slider limits
 * @param {(t: number) => void} props.onThresholdChange
 */
export function OperatingPointCard({ m, op, threshold, range, onThresholdChange }) {
  const v = m.verification
  const eer = v.eer_threshold
  const step = (range.max - range.min) / 400 || 0.01

  return (
    <Card title="Operating point" subtitle="Move the threshold; the dot moves along the verification ROC">
      <div className="range-row">
        <input
          type="range"
          min={range.min}
          max={range.max}
          step={step}
          value={threshold}
          onChange={(e) => onThresholdChange(parseFloat(e.target.value))}
          aria-label="Verification distance threshold"
        />
        <output aria-live="polite">{threshold.toFixed(2)}</output>
      </div>
      {eer !== null && (
        <div className="row gap wrap">
          <button type="button" className="btn btn-ghost" onClick={() => onThresholdChange(eer)}>
            Jump to EER ({num(eer, 2)})
          </button>
        </div>
      )}
      {op && <OperatingTable op={op} nGenuine={v.n_genuine} nImpostor={v.n_impostor} />}
      {m.detection && (
        <p className="muted small">
          Detector at score 0.5: detection rate {pct(m.detection.detection_rate_at_0_5)}, false positives{' '}
          {pct(m.detection.false_positive_rate_at_0_5)} ({count(m.detection.n_positive)} faces / {count(m.detection.n_negative)} non-faces).
        </p>
      )}
    </Card>
  )
}

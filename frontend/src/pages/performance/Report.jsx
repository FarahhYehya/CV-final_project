import { useMemo, useState } from 'react'
import { Card, Kpi } from '../../components/ui'
import { operatingPoint, rejectionPoints, thresholdPoints } from '../../lib/charts'
import { count, num, pct } from '../../lib/format'
import { CmcCard } from './CmcCard'
import { ConfusionMatrix } from './ConfusionMatrix'
import { DistanceHistogramCard } from './DistanceHistogramCard'
import { EvalRunner } from './EvalRunner'
import { OperatingPointCard } from './OperatingPointCard'
import { PerKCard } from './PerKCard'
import { RejectionCard } from './RejectionCard'
import { RocCard } from './RocCard'

/** @typedef {import('../../types').Metrics} Metrics */

/**
 * Headline numbers of the evaluation.
 * @param {{ m: Metrics }} props
 */
function KpiRow({ m }) {
  const { identification: id, verification: v } = m
  return (
    <div className="kpis kpis-4">
      <Kpi label="Rank-1 accuracy" value={pct(id.rank1_accuracy)} hint={`${id.n_correct} / ${m.n_test} test faces`} />
      <Kpi label="Verification AUC" value={num(v.auc, 3)} hint={`${count(v.n_genuine)} genuine / ${count(v.n_impostor)} impostor pairs`} />
      <Kpi label="Equal error rate" value={pct(v.eer)} hint={`at distance ${num(v.eer_threshold, 2)}`} />
      <Kpi label="Macro F1" value={num(id.macro_f1, 3)} hint={`P ${num(id.macro_precision, 3)} / R ${num(id.macro_recall, 3)}`} />
    </div>
  )
}

/**
 * Verification threshold shared by the ROC dot, the operating-point table and the histogram.
 * @param {Metrics['verification']} verification
 */
function useVerificationThreshold(verification) {
  const points = useMemo(() => thresholdPoints(verification.roc), [verification])
  const range = {
    min: points.length ? points[0].threshold : 0,
    max: points.length ? points[points.length - 1].threshold : 1,
  }
  const eer = verification.eer_threshold
  const [threshold, setThreshold] = useState(() => eer ?? (range.min + range.max) / 2)
  const op = useMemo(() => operatingPoint(points, threshold), [points, threshold])
  return { threshold, setThreshold, range, op }
}

/**
 * The full performance report for one metrics.json. Remount (key) it when the metrics change.
 * @param {{ m: Metrics, reload: () => void }} props
 */
export function Report({ m, reload }) {
  const { threshold, setThreshold, range, op } = useVerificationThreshold(m.verification)
  const rejection = useMemo(() => rejectionPoints(m.rejection), [m.rejection])
  const perK = m.per_k ?? []
  const cm = m.identification.confusion_matrix ?? []

  return (
    <>
      <div className="row between wrap gap">
        <p className="muted small">
          Generated {m.generated_at} - k = {m.k}, {m.n_train} train / {m.n_test} test faces, {m.n_classes} people.
        </p>
        <EvalRunner onFinished={reload} compact />
      </div>
      <KpiRow m={m} />

      <div className="grid grid-roc">
        <RocCard m={m} op={op} />
        <OperatingPointCard m={m} op={op} threshold={threshold} range={range} onThresholdChange={setThreshold} />
      </div>

      <div className="grid grid-2">
        <DistanceHistogramCard verification={m.verification} threshold={threshold} />
        <CmcCard cmc={m.identification.cmc} />
      </div>

      <div className="grid grid-2">
        {perK.length > 0 && <PerKCard perK={perK} modelK={m.k} />}
        {rejection.length > 0 && <RejectionCard points={rejection} />}
      </div>

      {cm.length > 0 && (
        <Card title="Confusion matrix" subtitle={`Identification on the test set (${cm.length} people)`}>
          <ConfusionMatrix cm={cm} />
        </Card>
      )}
    </>
  )
}

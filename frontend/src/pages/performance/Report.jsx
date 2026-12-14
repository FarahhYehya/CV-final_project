import { useMemo, useState } from 'react'
import { Kpi } from '../../components/ui'
import { operatingPoint, thresholdPoints } from '../../lib/charts'
import { count, num, pct } from '../../lib/format'
import { OperatingPointCard } from './OperatingPointCard'
import { PerKCard } from './PerKCard'
import { RocCard } from './RocCard'

/** @typedef {import('../../types').Metrics} Metrics */

/**
 * Headline numbers of the evaluation.
 * @param {{ m: Metrics }} props
 */
function KpiRow({ m }) {
  const { identification: id, verification: v } = m
  const at = v.at_eer_threshold
  return (
    <div className="kpis kpis-4">
      <Kpi label="Rank-1 accuracy" value={pct(id.rank1_accuracy)} hint={`${id.n_correct} / ${m.n_test} test faces`} />
      <Kpi label="Verification AUC" value={num(v.auc, 3)} hint={`${count(v.n_genuine)} genuine / ${count(v.n_impostor)} impostor pairs`} />
      <Kpi label="Equal error rate" value={pct(v.eer)} hint={`at distance ${num(v.eer_threshold, 2)}`} />
      <Kpi label="F1 at EER threshold" value={num(at.f1, 3)} hint={`accuracy ${pct(at.accuracy)}, P ${num(at.precision, 3)} / R ${num(at.recall, 3)}`} />
    </div>
  )
}

/**
 * Verification threshold shared by the ROC dot and the operating-point table.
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
 * @param {{ m: Metrics }} props
 */
export function Report({ m }) {
  const { threshold, setThreshold, range, op } = useVerificationThreshold(m.verification)
  const perK = m.per_k ?? []

  return (
    <>
      <p className="muted small">
        Generated {m.generated_at} - k = {m.k}, {m.n_train} train / {m.n_test} test faces, {m.n_classes} people.
      </p>
      <KpiRow m={m} />

      <div className="grid grid-roc">
        <RocCard m={m} op={op} />
        <OperatingPointCard m={m} op={op} threshold={threshold} range={range} onThresholdChange={setThreshold} />
      </div>

      {perK.length > 0 && <PerKCard perK={perK} modelK={m.k} />}
    </>
  )
}

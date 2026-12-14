import { useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card } from '../../components/ui'
import { rocPoints } from '../../lib/charts'
import { num } from '../../lib/format'
import { C, UNIT_TICKS, axisLabel, axisTick, formatUnitTick, tooltipStyle } from '../../theme'

/** @typedef {import('../../types').Metrics} Metrics */

/**
 * One optional extra curve drawn on top of the verification ROC.
 * @typedef {object} Overlay
 * @property {'open' | 'detection' | 'rejection'} key
 * @property {string} label
 * @property {import('../../lib/charts').Point[]} points
 * @property {string} color
 */

/**
 * Optional extra ROC curves present in metrics.json.
 * @param {Metrics} m
 * @returns {Overlay[]}
 */
function buildOverlays(m) {
  const all = [
    m.open_set ? { key: 'open', label: `Open-set (AUC ${num(m.open_set.auc, 3)})`, points: rocPoints(m.open_set.roc), color: C.orange } : null,
    m.detection ? { key: 'detection', label: `Detection (AUC ${num(m.detection.auc, 3)})`, points: rocPoints(m.detection.roc), color: C.aqua } : null,
    m.rejection ? { key: 'rejection', label: `Rejection (AUC ${num(m.rejection.auc, 3)})`, points: rocPoints(m.rejection.roc), color: C.violet } : null,
  ]
  return all.filter((o) => o !== null)
}

/**
 * Collapsible notes on how each curve was computed (when metrics.json describes them).
 * @param {{ m: Metrics }} props
 */
function CurveNotes({ m }) {
  const notes = [
    { label: 'Verification', text: m.verification.description },
    { label: 'Open-set', text: m.open_set?.description },
    { label: 'Detection', text: m.detection?.description },
  ].filter((n) => n.text)
  if (!notes.length) return null
  return (
    <details className="details">
      <summary>How these curves were computed</summary>
      {notes.map((n) => (
        <p key={n.label} className="small">
          <strong>{n.label}:</strong> {n.text}
        </p>
      ))}
    </details>
  )
}

/**
 * Verification ROC with toggleable overlay curves and the current operating point.
 * @param {{ m: Metrics, op: import('../../lib/charts').ThresholdPoint | null }} props
 */
export function RocCard({ m, op }) {
  // which overlay curves are switched on, by Overlay key
  const [visible, setVisible] = useState({ open: true, detection: true, rejection: false })
  const overlays = buildOverlays(m)
  const v = m.verification

  return (
    <Card title="ROC curve - verification" subtitle="Is this face the claimed person? Accept if distance ≤ threshold.">
      <div className="row gap wrap toggles">
        {overlays.map((o) => (
          <label key={o.key} className="chip">
            <input type="checkbox" checked={visible[o.key]} onChange={(e) => setVisible((s) => ({ ...s, [o.key]: e.target.checked }))} />
            <span className="chip-swatch" style={{ background: o.color }} />
            {o.label}
          </label>
        ))}
      </div>
      <div className="chart-lg" role="img" aria-label={`Verification ROC curve, AUC ${num(v.auc, 3)}`}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart margin={{ top: 10, right: 16, bottom: 22, left: 4 }}>
            <CartesianGrid stroke="var(--grid)" />
            <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={UNIT_TICKS} tick={axisTick} stroke="var(--axis)" tickFormatter={formatUnitTick} label={axisLabel('false positive rate', -12)} />
            <YAxis dataKey="y" type="number" domain={[0, 1]} ticks={UNIT_TICKS} tick={axisTick} stroke="var(--axis)" tickFormatter={formatUnitTick} label={axisLabel('true positive rate', 10, -90)} />
            <Tooltip contentStyle={tooltipStyle} formatter={(val) => Number(val).toFixed(3)} labelFormatter={(l) => `FPR ${Number(l).toFixed(3)}`} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--axis)" strokeDasharray="4 4" />
            <Line data={rocPoints(v.roc)} dataKey="y" name={`Verification (AUC ${num(v.auc, 3)})`} stroke={C.blue} strokeWidth={2.5} dot={false} isAnimationActive={false} />
            {overlays
              .filter((o) => visible[o.key])
              .map((o) => (
                <Line key={o.key} data={o.points} dataKey="y" name={o.label} stroke={o.color} strokeWidth={2} dot={false} isAnimationActive={false} />
              ))}
            {op && <ReferenceDot x={op.fpr} y={op.tpr} r={7} fill={C.blue} stroke="var(--surface)" strokeWidth={2} />}
            <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <CurveNotes m={m} />
    </Card>
  )
}

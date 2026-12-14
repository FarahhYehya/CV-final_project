import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Badge, Card } from '../../components/ui'
import { rocPoints } from '../../lib/charts'
import { num, pct } from '../../lib/format'
import { SERIES, UNIT_TICKS, axisLabel, axisTick, formatUnitTick, tooltipStyle } from '../../theme'

/**
 * Verification ROC for several k values, plus an AUC / EER / rank-1 table.
 * @param {{ perK: NonNullable<import('../../types').Metrics['per_k']>, modelK: number }} props
 */
export function PerKCard({ perK, modelK }) {
  const shown = perK.slice(0, SERIES.length)
  return (
    <Card title="ROC for different k" subtitle="Verification ROC with k eigenfaces">
      <div className="chart-md" role="img" aria-label="Verification ROC curves for different numbers of eigenfaces">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart margin={{ top: 10, right: 16, bottom: 22, left: 4 }}>
            <CartesianGrid stroke="var(--grid)" />
            <XAxis dataKey="x" type="number" domain={[0, 1]} ticks={UNIT_TICKS} tick={axisTick} stroke="var(--axis)" tickFormatter={formatUnitTick} label={axisLabel('false positive rate', -12)} />
            <YAxis dataKey="y" type="number" domain={[0, 1]} ticks={UNIT_TICKS} tick={axisTick} stroke="var(--axis)" tickFormatter={formatUnitTick} />
            <Tooltip contentStyle={tooltipStyle} formatter={(val) => Number(val).toFixed(3)} labelFormatter={(l) => `FPR ${Number(l).toFixed(3)}`} />
            <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="var(--axis)" strokeDasharray="4 4" />
            {shown.map((p, i) => (
              <Line key={p.k} data={rocPoints(p.roc)} dataKey="y" name={`k = ${p.k} (AUC ${num(p.auc, 3)})`} stroke={SERIES[i]} strokeWidth={2} dot={false} isAnimationActive={false} />
            ))}
            <Legend verticalAlign="top" height={40} wrapperStyle={{ fontSize: 12 }} />
          </LineChart>
        </ResponsiveContainer>
      </div>
      <table className="table">
        <thead>
          <tr><th>k</th><th>AUC</th><th>EER</th><th>rank-1</th></tr>
        </thead>
        <tbody>
          {shown.map((p) => (
            <tr key={p.k} className={p.k === modelK ? 'hl-row' : ''}>
              <td>
                {p.k} {p.k === modelK && <Badge kind="info">model</Badge>}
              </td>
              <td>{num(p.auc, 3)}</td>
              <td>{pct(p.eer)}</td>
              <td>{pct(p.rank1_accuracy)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  )
}

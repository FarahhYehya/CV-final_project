import { useMemo } from 'react'
import { Area, AreaChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card } from '../../components/ui'
import { histPoints } from '../../lib/charts'
import { C, axisLabel, axisTick, tooltipStyle } from '../../theme'

/**
 * Fraction -> percent text, e.g. percent(0.25, 0) = "25%".
 * @param {unknown} v
 * @param {number} digits
 */
const percent = (v, digits) => `${(Number(v) * 100).toFixed(digits)}%`

/**
 * Genuine vs impostor distance distributions with the current threshold line.
 * @param {{ verification: import('../../types').Metrics['verification'], threshold: number }} props
 */
export function DistanceHistogramCard({ verification, threshold }) {
  const genuine = useMemo(() => histPoints(verification.genuine_hist), [verification])
  const impostor = useMemo(() => histPoints(verification.impostor_hist), [verification])

  return (
    <Card title="Genuine vs impostor distances" subtitle="Share of pairs per distance bin; the line is the current threshold">
      <div className="chart-md" role="img" aria-label="Histogram of genuine and impostor distances">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart margin={{ top: 10, right: 16, bottom: 22, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="x" type="number" domain={['dataMin', 'dataMax']} tick={axisTick} stroke="var(--axis)" tickFormatter={(x) => Number(x).toFixed(0)} label={axisLabel('distance in face space', -12)} />
            <YAxis tick={axisTick} stroke="var(--axis)" tickFormatter={(y) => percent(y, 0)} />
            <Tooltip contentStyle={tooltipStyle} formatter={(val) => percent(val, 2)} labelFormatter={(l) => `distance ${Number(l).toFixed(1)}`} />
            <Area data={genuine} dataKey="y" name="genuine (same person)" type="stepAfter" stroke={C.blue} fill={C.blue} fillOpacity={0.25} strokeWidth={2} isAnimationActive={false} />
            <Area data={impostor} dataKey="y" name="impostor (different people)" type="stepAfter" stroke={C.orange} fill={C.orange} fillOpacity={0.2} strokeWidth={2} isAnimationActive={false} />
            <ReferenceLine x={threshold} stroke="var(--text)" strokeDasharray="4 3" label={{ value: `t = ${threshold.toFixed(1)}`, fill: 'var(--text)', fontSize: 11, position: 'insideTopRight' }} />
            <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

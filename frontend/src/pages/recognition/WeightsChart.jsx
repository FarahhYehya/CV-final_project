import { useMemo } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { weightBars } from '../../lib/charts'
import { C, axisTick, tooltipStyle } from '../../theme'

/**
 * Bar chart of the face's projection weights on the first eigenfaces (sign coloured).
 * @param {{ weights: number[] }} props
 */
export function WeightsChart({ weights }) {
  const data = useMemo(() => weightBars(weights), [weights])
  return (
    <>
      <div className="chart-sm" role="img" aria-label="Projection weights on the first eigenfaces">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -12 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="name" tick={axisTick} stroke="var(--axis)" />
            <YAxis tick={axisTick} stroke="var(--axis)" />
            <ReferenceLine y={0} stroke="var(--axis)" />
            <Tooltip contentStyle={tooltipStyle} cursor={{ fill: 'var(--hover)' }} formatter={(v) => [Number(v).toFixed(2), 'weight']} />
            <Bar dataKey="value" radius={[4, 4, 4, 4]} maxBarSize={28} isAnimationActive={false}>
              {data.map((w) => (
                <Cell key={w.name} fill={w.value >= 0 ? C.blue : C.orange} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
      <p className="muted small">Blue = positive, orange = negative weight on that eigenface.</p>
    </>
  )
}

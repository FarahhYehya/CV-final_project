import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card } from '../../components/ui'
import { C, axisLabel, axisTick, tooltipStyle } from '../../theme'

/**
 * Accuracy on the accepted faces as more low-confidence faces are rejected.
 * @param {{ points: import('../../lib/charts').Point[] }} props
 */
export function RejectionCard({ points }) {
  return (
    <Card title="Accuracy vs rejection" subtitle="Rejecting the least confident faces (largest distance) raises accuracy on the rest">
      <div className="chart-md" role="img" aria-label="Accuracy versus rejection rate">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{ top: 10, right: 16, bottom: 22, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="x" type="number" domain={[0, 'dataMax']} tick={axisTick} stroke="var(--axis)" unit="%" label={axisLabel('test faces rejected', -12)} />
            <YAxis domain={[0, 100]} tick={axisTick} stroke="var(--axis)" unit="%" />
            <Tooltip contentStyle={tooltipStyle} formatter={(val) => [`${val}%`, 'accuracy on accepted']} labelFormatter={(l) => `${l}% rejected`} />
            <Line dataKey="y" stroke={C.blue} strokeWidth={2} dot={false} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

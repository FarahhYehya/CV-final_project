import { useMemo } from 'react'
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card } from '../../components/ui'
import { cmcPoints } from '../../lib/charts'
import { C, axisLabel, axisTick, tooltipStyle } from '../../theme'

/**
 * Cumulative match characteristic: accuracy within the top-r matches.
 * @param {{ cmc: import('../../types').Metrics['identification']['cmc'] }} props
 */
export function CmcCard({ cmc }) {
  const data = useMemo(() => cmcPoints(cmc), [cmc])
  return (
    <Card title="CMC curve" subtitle="Identification: correct person within the top-r matches">
      <div className="chart-md" role="img" aria-label="CMC curve">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 10, right: 16, bottom: 22, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis dataKey="rank" type="number" domain={['dataMin', 'dataMax']} tick={axisTick} stroke="var(--axis)" allowDecimals={false} label={axisLabel('rank r', -12)} />
            <YAxis domain={[0, 100]} tick={axisTick} stroke="var(--axis)" unit="%" />
            <Tooltip contentStyle={tooltipStyle} formatter={(val) => [`${val}%`, 'accuracy']} labelFormatter={(l) => `rank ${l}`} />
            <Line dataKey="acc" stroke={C.blue} strokeWidth={2} dot={{ r: 4, fill: C.blue, stroke: 'var(--surface)', strokeWidth: 2 }} isAnimationActive={false} />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

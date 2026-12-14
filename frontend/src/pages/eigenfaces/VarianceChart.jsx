import { useMemo } from 'react'
import { Area, AreaChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { Card } from '../../components/ui'
import { varianceCurve } from '../../lib/charts'
import { C, axisLabel, axisTick, tooltipStyle } from '../../theme'

/**
 * Cumulative explained variance vs k, marking the model's k and the slider's k.
 * @param {{ info: import('../../types').ModelInfo, sliderK: number }} props
 */
export function VarianceChart({ info, sliderK }) {
  const curve = useMemo(() => varianceCurve(info), [info])
  return (
    <Card title="Explained variance" subtitle="Cumulative share of variance kept by the first k eigenfaces">
      <div className="chart-md" role="img" aria-label="Cumulative explained variance by number of eigenfaces">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={curve} margin={{ top: 10, right: 20, bottom: 18, left: 0 }}>
            <CartesianGrid stroke="var(--grid)" vertical={false} />
            <XAxis
              dataKey="k"
              type="number"
              domain={[1, info.n_components]}
              tick={axisTick}
              stroke="var(--axis)"
              label={axisLabel('number of eigenfaces k', -10)}
            />
            <YAxis domain={[0, 100]} tick={axisTick} stroke="var(--axis)" unit="%" />
            <Tooltip
              contentStyle={tooltipStyle}
              formatter={(v, name) => [`${v}%`, name === 'cumulative' ? 'cumulative variance' : 'this eigenface']}
              labelFormatter={(l) => `k = ${l}`}
            />
            <Area type="monotone" dataKey="cumulative" stroke={C.blue} strokeWidth={2} fill={C.blue} fillOpacity={0.12} dot={false} isAnimationActive={false} />
            <ReferenceLine
              x={info.k}
              stroke={C.orange}
              strokeDasharray="4 3"
              label={{ value: `chosen k = ${info.k}`, fill: 'var(--text)', fontSize: 12, position: 'insideTopRight' }}
            />
            <ReferenceLine x={sliderK} stroke="var(--text-2)" strokeDasharray="2 3" />
            <ReferenceLine
              y={95}
              stroke="var(--axis)"
              strokeDasharray="2 4"
              label={{ value: '95%', fill: 'var(--text-2)', fontSize: 11, position: 'insideBottomRight' }}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
    </Card>
  )
}

import { Card, Switch } from '../../components/ui'

/**
 * Switch + slider for the unknown-person distance threshold.
 * @param {{ threshold: import('../../hooks/useRecognitionThreshold').RecognitionThreshold, max: number }} props
 */
export function ThresholdCard({ threshold, max }) {
  const { value, setValue, enabled, setEnabled, defaults } = threshold
  return (
    <Card title="Unknown-person threshold" subtitle={`Accept if distance ≤ threshold. Default: ${defaults.source}.`}>
      <Switch checked={enabled} onChange={setEnabled}>
        Reject faces farther than the threshold
      </Switch>
      <div className={`range-row ${enabled ? '' : 'disabled'}`}>
        <input
          type="range"
          min={0}
          max={max}
          step={0.5}
          value={value}
          disabled={!enabled}
          onChange={(e) => setValue(parseFloat(e.target.value))}
          aria-label="Distance threshold"
        />
        <output aria-live="polite">{value.toFixed(1)}</output>
      </div>
    </Card>
  )
}

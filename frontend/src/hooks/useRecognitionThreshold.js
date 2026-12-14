import { useMemo, useState } from 'react'
import { api } from '../api'
import { thresholdDefaults } from '../lib/recognition'
import { useAsync } from './useAsync'

/**
 * What useRecognitionThreshold returns (passed on to the threshold card and result view).
 * @typedef {object} RecognitionThreshold
 * @property {number} value current slider value
 * @property {(value: number) => void} setValue
 * @property {boolean} enabled
 * @property {(enabled: boolean) => void} setEnabled
 * @property {import('../lib/recognition').ThresholdDefaults} defaults
 * @property {number | null} active the threshold to apply, or null when rejection is switched off
 */

/**
 * Unknown-person threshold for the Recognition page. Defaults to the EER threshold from
 * metrics.json (a missing file is fine: a fallback is used) until the user moves the slider.
 * @returns {RecognitionThreshold}
 */
export function useRecognitionThreshold() {
  const metrics = useAsync(api.performance)
  const defaults = useMemo(() => thresholdDefaults(metrics.data), [metrics.data])
  const [manual, setManual] = useState(null)
  const [enabled, setEnabled] = useState(true)
  const value = manual ?? defaults.value

  return {
    value,
    setValue: setManual,
    enabled,
    setEnabled,
    defaults,
    /** the threshold to apply, or null when rejection is switched off */
    active: enabled ? value : null,
  }
}

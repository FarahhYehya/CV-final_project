// Unknown-person threshold logic for the Recognition page (applied client-side).

/** @typedef {import('../types').Metrics} Metrics */

/**
 * @typedef {object} ThresholdDefaults
 * @property {number} value
 * @property {string} source
 * @property {number} max suggested slider maximum
 */

/** Used when metrics.json is missing (roughly the EER threshold of the shipped model). */
export const FALLBACK_THRESHOLD = 46
const FALLBACK_MAX = 120

/**
 * Default threshold = EER threshold from the evaluation; slider max covers all ROC thresholds.
 * @param {Metrics | null} metrics
 * @returns {ThresholdDefaults}
 */
export function thresholdDefaults(metrics) {
  const eer = metrics?.verification?.eer_threshold
  if (typeof eer !== 'number' || !Number.isFinite(eer)) {
    return { value: FALLBACK_THRESHOLD, source: 'default (no metrics yet)', max: FALLBACK_MAX }
  }
  const finite = (metrics?.verification.roc.thresholds ?? []).filter(
    (t) => typeof t === 'number' && Number.isFinite(t),
  )
  const rocMax = finite.length ? Math.ceil(Math.max(...finite, eer) * 1.05) : FALLBACK_MAX
  return {
    value: Math.round(eer * 10) / 10,
    source: 'EER threshold from metrics.json',
    max: Math.max(rocMax, Math.ceil(eer * 2)),
  }
}

/**
 * A face is unknown when its nearest distance exceeds the threshold (null threshold = never).
 * @param {number | null} distance
 * @param {number | null} threshold
 * @returns {boolean}
 */
export function isUnknown(distance, threshold) {
  if (distance === null || threshold === null) return false
  return distance > threshold
}

/**
 * Scale for the distance bars: the slider max, widened so every match fits with 10% headroom.
 * @param {number} sliderMax
 * @param {number[]} distances
 * @returns {number}
 */
export function distanceScale(sliderMax, distances) {
  // the small epsilon keeps float noise (100 * 1.1 = 110.00000000000001) from rounding up
  return Math.max(sliderMax, ...distances.map((d) => Math.ceil(d * 1.1 - 1e-9)))
}

/**
 * Position of `value` on a 0..scale bar, in percent (clamped to 0..100).
 * @param {number} value
 * @param {number} scale
 * @returns {number}
 */
export function barPercent(value, scale) {
  if (scale <= 0) return 0
  return Math.min(100, Math.max(0, (value / scale) * 100))
}

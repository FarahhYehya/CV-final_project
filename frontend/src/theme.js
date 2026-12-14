// Chart colours: CSS custom properties defined in index.css (light + dark steps),
// so charts follow the theme toggle. Categorical slots in fixed order.
export const C = {
  blue: 'var(--series-1)',
  orange: 'var(--series-2)',
  aqua: 'var(--series-3)',
  yellow: 'var(--series-4)',
  magenta: 'var(--series-5)',
  green: 'var(--series-6)',
  violet: 'var(--series-7)',
  red: 'var(--series-8)',
}

export const SERIES = [C.blue, C.orange, C.aqua, C.yellow, C.magenta, C.green, C.violet, C.red]

/** Inline style object for every Recharts tooltip. */
export const tooltipStyle = {
  background: 'var(--surface)',
  border: '1px solid var(--border)',
  borderRadius: 8,
  color: 'var(--text)',
  fontSize: 12,
  boxShadow: 'var(--shadow)',
}

export const axisTick = { fill: 'var(--text-2)', fontSize: 11 }

/**
 * Axis title below an x-axis (or beside a y-axis when `angle` = -90).
 * @param {string} value label text
 * @param {number} offset distance from the axis in pixels
 * @param {number} [angle] -90 for a vertical y-axis title
 */
export function axisLabel(value, offset, angle) {
  const position = angle === -90 ? 'insideLeft' : 'insideBottom'
  return { value, offset, angle, position, fill: 'var(--text-2)', fontSize: 12 }
}

/** Tick positions for 0..1 rate axes (ROC curves). */
export const UNIT_TICKS = [0, 0.2, 0.4, 0.6, 0.8, 1]

/** @param {number} v */
export const formatUnitTick = (v) => v.toFixed(1)

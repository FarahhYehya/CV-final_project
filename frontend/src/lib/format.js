// Number formatting helpers. Missing values (null / undefined / NaN) render as "-".
// Every formatter takes `v` as a number, null or undefined.

const isMissing = (v) => v === null || v === undefined || Number.isNaN(v)

/**
 * 0.953 -> "95.3%"
 * @param {number | null | undefined} v
 * @param {number} [digits]
 * @returns {string}
 */
export function pct(v, digits = 1) {
  return isMissing(v) ? '-' : `${(v * 100).toFixed(digits)}%`
}

/**
 * 3.14159 -> "3.14"
 * @param {number | null | undefined} v
 * @param {number} [digits]
 * @returns {string}
 */
export function num(v, digits = 2) {
  return isMissing(v) ? '-' : v.toFixed(digits)
}

/**
 * 12345 -> "12,345" (locale grouping, no decimals)
 * @param {number | null | undefined} v
 * @returns {string}
 */
export function count(v) {
  return isMissing(v) ? '-' : Math.round(v).toLocaleString()
}

/**
 * 41.7 -> "42 ms"
 * @param {number | null | undefined} v
 * @returns {string}
 */
export function ms(v) {
  return isMissing(v) ? '-' : `${v.toFixed(0)} ms`
}

/**
 * 3 -> "03"
 * @param {number} n
 * @returns {string}
 */
export function pad2(n) {
  return String(n).padStart(2, '0')
}

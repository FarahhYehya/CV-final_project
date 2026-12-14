// Pure transforms from API data to the point arrays the recharts components plot.

/** @typedef {import('../types').Figure} Figure */
/** @typedef {import('../types').Hist} Hist */
/** @typedef {import('../types').Metrics} Metrics */
/** @typedef {import('../types').ModelInfo} ModelInfo */
/** @typedef {import('../types').Roc} Roc */

/** @typedef {{ x: number, y: number }} Point */

/**
 * One ROC point with the distance threshold that produced it.
 * @typedef {{ fpr: number, tpr: number, threshold: number }} ThresholdPoint
 */

const isFiniteNumber = (v) => typeof v === 'number' && Number.isFinite(v)

/**
 * Round to `digits` decimals and return a number (for tidy tooltips).
 * @param {number} v
 * @param {number} digits
 * @returns {number}
 */
export function round(v, digits) {
  const f = 10 ** digits
  return Math.round(v * f) / f
}

/**
 * ROC arrays -> [{x: fpr, y: tpr}], dropping non-finite entries.
 * @param {Roc | null | undefined} roc
 * @returns {Point[]}
 */
export function rocPoints(roc) {
  if (!roc) return []
  const points = []
  roc.fpr.forEach((fpr, i) => {
    const tpr = roc.tpr[i]
    if (isFiniteNumber(fpr) && isFiniteNumber(tpr)) points.push({ x: fpr, y: tpr })
  })
  return points
}

/**
 * Histogram -> points at bin centres, y = fraction of all samples. Accepts bin edges or centres.
 * @param {Hist | null | undefined} hist
 * @returns {Point[]}
 */
export function histPoints(hist) {
  if (!hist?.counts?.length) return []
  const total = hist.counts.reduce((a, b) => a + b, 0) || 1
  const hasEdges = hist.bins.length === hist.counts.length + 1
  return hist.counts.map((c, i) => {
    const centre = hasEdges ? (hist.bins[i] + hist.bins[i + 1]) / 2 : hist.bins[i]
    return { x: round(centre, 3), y: c / total }
  })
}

/**
 * ROC points that have a finite threshold, sorted by increasing threshold.
 * @param {Roc} roc
 * @returns {ThresholdPoint[]}
 */
export function thresholdPoints(roc) {
  const thresholds = roc.thresholds ?? []
  const points = []
  roc.fpr.forEach((fpr, i) => {
    const tpr = roc.tpr[i]
    const threshold = thresholds[i]
    if (isFiniteNumber(fpr) && isFiniteNumber(tpr) && isFiniteNumber(threshold)) points.push({ fpr, tpr, threshold })
  })
  return points.sort((a, b) => a.threshold - b.threshold)
}

/**
 * Operating point for "accept if distance <= t": the point with the largest ROC threshold
 * that is still <= t (the first point when t is below all of them). `points` must be sorted.
 * @param {ThresholdPoint[]} points
 * @param {number} t
 * @returns {ThresholdPoint | null}
 */
export function operatingPoint(points, t) {
  if (!points.length) return null
  let best = points[0]
  for (const p of points) {
    if (p.threshold > t + 1e-9) break
    best = p
  }
  return best
}

/**
 * Confusion counts at an operating point, from the number of genuine / impostor pairs.
 * @param {ThresholdPoint} point
 * @param {number} nGenuine
 * @param {number} nImpostor
 * @returns {{ tp: number, fn: number, fp: number, tn: number }}
 */
export function confusionCounts(point, nGenuine, nImpostor) {
  const tp = Math.round(point.tpr * nGenuine)
  const fp = Math.round(point.fpr * nImpostor)
  return { tp, fn: nGenuine - tp, fp, tn: nImpostor - fp }
}

/**
 * CMC -> [{rank, acc}] with accuracy in percent.
 * @param {{ ranks: number[], accuracy: number[] }} cmc
 * @returns {{ rank: number, acc: number }[]}
 */
export function cmcPoints(cmc) {
  return cmc.ranks.map((rank, i) => ({ rank, acc: round(cmc.accuracy[i] * 100, 2) }))
}

/**
 * Accuracy-vs-rejection curve -> [{x: % rejected, y: % accuracy on accepted}].
 * @param {Metrics['rejection']} rejection
 * @returns {Point[]}
 */
export function rejectionPoints(rejection) {
  if (!rejection) return []
  return rejection.rejection_rate.map((rate, i) => ({
    x: round(rate * 100, 2),
    y: round((rejection.accuracy_accepted[i] ?? 0) * 100, 2),
  }))
}

/**
 * Explained variance per k, in percent: cumulative and for that single eigenface.
 * @param {ModelInfo | null} info
 * @returns {{ k: number, cumulative: number, single: number }[]}
 */
export function varianceCurve(info) {
  if (!info) return []
  return info.cumulative_variance.map((v, i) => ({
    k: i + 1,
    cumulative: round(v * 100, 2),
    single: round((info.explained_variance[i] ?? 0) * 100, 3),
  }))
}

/**
 * Projection weights -> bar data named w1, w2, ...
 * @param {number[]} weights
 * @returns {{ name: string, value: number }[]}
 */
export function weightBars(weights) {
  return weights.map((value, i) => ({ name: `w${i + 1}`, value }))
}

/**
 * Share of a confusion-matrix row that falls in column `col`.
 * @param {number[]} row
 * @param {number} col
 * @returns {number}
 */
export function rowShare(row, col) {
  const total = row.reduce((a, b) => a + b, 0)
  return total ? row[col] / total : 0
}

/**
 * Cell colour intensity in [0, 1]: 0 for empty cells, otherwise 0.15..1 scaled by value / max.
 * @param {number} value
 * @param {number} max
 * @returns {number}
 */
export function cellAlpha(value, max) {
  if (value <= 0 || max <= 0) return 0
  return 0.15 + 0.85 * (value / max)
}

/**
 * Groups figures by their `group` field, keeping the original order.
 * @param {Figure[]} figures
 * @returns {[string, Figure[]][]}
 */
export function groupFigures(figures) {
  const groups = new Map()
  for (const f of figures) {
    const list = groups.get(f.group) ?? []
    list.push(f)
    groups.set(f.group, list)
  }
  return [...groups.entries()]
}

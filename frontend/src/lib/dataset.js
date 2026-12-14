// Georgia Tech face dataset layout: 50 people (s01..s50) x 15 photos (01..15).
import { pad2 } from './format'

/** @typedef {import('../types').ImageSelection} ImageSelection */
/** @typedef {import('../types').PhotoSplit} PhotoSplit */

/** @typedef {{ subject: string, index: number }} PhotoRef */

/** "s01" .. "s50" */
export const SUBJECTS = Array.from({ length: 50 }, (_, i) => `s${pad2(i + 1)}`)
/** 1 .. 15 */
export const PHOTO_INDICES = Array.from({ length: 15 }, (_, i) => i + 1)

/**
 * { subject: "s03", index: 7 } -> "s03/07"
 * @param {PhotoRef} ref
 * @returns {string}
 */
export function photoName(ref) {
  return `${ref.subject}/${pad2(ref.index)}`
}

/**
 * "s03/07" -> { subject: "s03", index: 7 }; null for anything else.
 * @param {string | null | undefined} name
 * @returns {PhotoRef | null}
 */
export function parsePhotoName(name) {
  const match = /^s(\d{1,3})\/(\d{1,3})$/i.exec(name?.trim() ?? '')
  if (!match) return null // "s1/7" is normalised to subject "s01" so it matches the dataset folders
  return { subject: `s${pad2(parseInt(match[1], 10))}`, index: parseInt(match[2], 10) }
}

/**
 * Parses a "?photo=sXX/NN" value, falling back to `fallback` when absent or malformed.
 * @param {string | null} value
 * @param {PhotoRef} fallback
 * @returns {PhotoRef}
 */
export function photoFromParam(value, fallback) {
  return parsePhotoName(value) ?? fallback
}

/**
 * Random dataset photo; `random` returns a number in [0, 1).
 * @param {() => number} [random]
 * @returns {PhotoRef}
 */
export function randomPhoto(random = Math.random) {
  const subject = SUBJECTS[Math.floor(random() * SUBJECTS.length)]
  const index = PHOTO_INDICES[Math.floor(random() * PHOTO_INDICES.length)]
  return { subject, index }
}

/**
 * Link to another page for one dataset photo, e.g. photoLink("/detect", "s01/02").
 * @param {string} page
 * @param {string} name
 * @returns {string}
 */
export function photoLink(page, name) {
  return `${page}?${new URLSearchParams({ photo: name })}`
}

const SPLIT_BADGE = { train: 'info', test: 'neutral', excluded: 'warn' }

/**
 * Badge colour for a photo's train / test / excluded split.
 * @param {PhotoSplit} split
 * @returns {'info' | 'neutral' | 'warn'}
 */
export function splitBadgeKind(split) {
  return SPLIT_BADGE[split]
}

/**
 * ImageSource selection for a dataset photo.
 * @param {PhotoRef} ref
 * @returns {ImageSelection}
 */
export function datasetSelection(ref) {
  const name = photoName(ref)
  return { datasetPath: name, file: null, label: `Dataset photo ${name}` }
}

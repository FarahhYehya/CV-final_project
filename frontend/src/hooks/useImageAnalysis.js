import { useCallback, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { api } from '../api'
import { datasetSelection, parsePhotoName } from '../lib/dataset'
import { useAsync } from './useAsync'
import { useErrorToast } from './useErrorToast'

/** @typedef {import('../types').ImageSelection} ImageSelection */

/**
 * Shared state of the Detection and Recognition pages: the selected image and the grayscale
 * switch. Nothing is selected until the user picks a photo, unless the page was opened with
 * "?photo=sXX/NN" (sent from the Dataset page).
 */
export function useImageInput() {
  const [params] = useSearchParams()
  const [selection, setSelection] = useState(() => {
    const photo = parsePhotoName(params.get('photo'))
    return photo ? datasetSelection(photo) : null
  })
  const [grayscale, setGrayscale] = useState(false)
  return { selection, setSelection, grayscale, setGrayscale }
}

/**
 * Runs POST /api/detect for the current input (nothing while no image is selected); stale
 * requests are aborted, errors toasted.
 * @param {ImageSelection | null} selection
 * @param {boolean} grayscale
 * @returns {import('./useAsync').AsyncState<import('../types').DetectResult>}
 */
export function useDetection(selection, grayscale) {
  const loader = useCallback(
    (signal) => api.detect(/** @type {ImageSelection} */ (selection), grayscale, signal),
    [selection, grayscale],
  )
  const state = useAsync(selection ? loader : null)
  useErrorToast(state.error)
  return state
}

/**
 * Runs POST /api/recognize without a threshold (the page applies its own threshold so the
 * slider is instant). Nothing runs while no image is selected. Stale requests are aborted,
 * errors toasted.
 * @param {ImageSelection | null} selection
 * @param {boolean} grayscale
 * @returns {import('./useAsync').AsyncState<import('../types').RecognizeResult>}
 */
export function useRecognition(selection, grayscale) {
  const loader = useCallback(
    (signal) => api.recognize(/** @type {ImageSelection} */ (selection), { grayscale, threshold: null, topK: 5 }, signal),
    [selection, grayscale],
  )
  const state = useAsync(selection ? loader : null)
  useErrorToast(state.error)
  return state
}

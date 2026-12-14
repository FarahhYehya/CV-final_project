import { useCallback, useState } from 'react'
import { api } from '../api'
import { datasetSelection } from '../lib/dataset'
import { useAsync } from './useAsync'
import { useErrorToast } from './useErrorToast'
import { useInitialPhoto } from './useInitialPhoto'

/** @typedef {import('../types').ImageSelection} ImageSelection */

/**
 * Shared state of the Detection and Recognition pages: the selected image (initially the
 * "?photo=" dataset photo or `fallback`) and the grayscale switch.
 * @param {import('../lib/dataset').PhotoRef} fallback
 */
export function useImageInput(fallback) {
  const initial = useInitialPhoto(fallback)
  const [selection, setSelection] = useState(() => datasetSelection(initial))
  const [grayscale, setGrayscale] = useState(false)
  return { selection, setSelection, grayscale, setGrayscale }
}

/**
 * Runs POST /api/detect for the current input; stale requests are aborted, errors toasted.
 * @param {ImageSelection} selection
 * @param {boolean} grayscale
 * @returns {import('./useAsync').AsyncState<import('../types').DetectResult>}
 */
export function useDetection(selection, grayscale) {
  const loader = useCallback((signal) => api.detect(selection, grayscale, signal), [selection, grayscale])
  const state = useAsync(loader)
  useErrorToast(state.error)
  return state
}

/**
 * Runs POST /api/recognize without a threshold (the page applies its own threshold so the
 * slider is instant). Stale requests are aborted, errors toasted.
 * @param {ImageSelection} selection
 * @param {boolean} grayscale
 * @returns {import('./useAsync').AsyncState<import('../types').RecognizeResult>}
 */
export function useRecognition(selection, grayscale) {
  const loader = useCallback(
    (signal) => api.recognize(selection, { grayscale, threshold: null, topK: 5 }, signal),
    [selection, grayscale],
  )
  const state = useAsync(loader)
  useErrorToast(state.error)
  return state
}

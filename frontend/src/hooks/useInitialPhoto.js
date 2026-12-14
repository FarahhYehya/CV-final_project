import { useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { photoFromParam } from '../lib/dataset'

/**
 * Dataset photo from the "?photo=sXX/NN" query parameter (read once on mount), else `fallback`.
 * @param {import('../lib/dataset').PhotoRef} fallback
 * @returns {import('../lib/dataset').PhotoRef}
 */
export function useInitialPhoto(fallback) {
  const [params] = useSearchParams()
  const [photo] = useState(() => photoFromParam(params.get('photo'), fallback))
  return photo
}

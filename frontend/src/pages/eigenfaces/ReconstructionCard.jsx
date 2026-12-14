import { useCallback, useState } from 'react'
import { api } from '../../api'
import { PhotoPicker } from '../../components/PhotoPicker'
import { Alert, Card, ImageFrame, Spinner } from '../../components/ui'
import { useAsync } from '../../hooks/useAsync'
import { useDebouncedValue } from '../../hooks/useDebouncedValue'
import { pct } from '../../lib/format'

/** @typedef {import('../../lib/dataset').PhotoRef} PhotoRef */

const STRIP_KS = [5, 10, 25, 50, 100, 200, 499]
const SLIDER_DEBOUNCE_MS = 120

/**
 * Reconstructions of one stored face crop: a single k (debounced) and the fixed strip.
 * @param {PhotoRef} photo
 * @param {number} k
 */
function useReconstructions(photo, k) {
  const debouncedK = useDebouncedValue(k, SLIDER_DEBOUNCE_MS)
  const singleLoader = useCallback(
    (signal) => api.reconstruct(photo.subject, photo.index, [debouncedK], signal),
    [photo, debouncedK],
  )
  const stripLoader = useCallback(
    (signal) => api.reconstruct(photo.subject, photo.index, STRIP_KS, signal),
    [photo],
  )
  return { single: useAsync(singleLoader), strip: useAsync(stripLoader) }
}

/**
 * Clickable thumbnails of the reconstruction at fixed k values.
 * @param {object} props
 * @param {import('../../types').Reconstruction} props.data
 * @param {number} props.selectedK
 * @param {(k: number) => void} props.onSelect
 */
function ReconstructionStrip({ data, selectedK, onSelect }) {
  return (
    <div className="recon-strip">
      {data.reconstructions.map((r, i) => (
        <button
          key={`${i}-${r.k}`}
          type="button"
          className={`recon-item ${r.k === selectedK ? 'selected' : ''}`}
          onClick={() => onSelect(r.k)}
          aria-pressed={r.k === selectedK}
        >
          <img src={r.image} alt={`Reconstruction with k = ${r.k}`} className="pixelated" />
          <span>k = {r.k}</span>
          <span className="muted small">{pct(r.error, 0)} err</span>
        </button>
      ))}
    </div>
  )
}

/**
 * Pick a photo and a k; shows the original crop next to its k-eigenface reconstruction.
 * @param {object} props
 * @param {PhotoRef} props.initialPhoto
 * @param {number} props.k
 * @param {number} props.maxK slider maximum (number of non-zero eigenfaces)
 * @param {(k: number) => void} props.onKChange
 */
export function ReconstructionCard({ initialPhoto, k, maxK, onKChange }) {
  const [photo, setPhoto] = useState(initialPhoto)
  const { single, strip } = useReconstructions(photo, k)
  const current = single.data?.reconstructions[0]
  const error = strip.error ?? single.error
  const caption = current ? `k = ${current.k} - error ${pct(current.error, 0)}` : 'loading'
  const splitNote = single.data?.in_training_set ? 'training photo (part of the PCA fit)' : 'not used for training'

  return (
    <Card title="Reconstruction" subtitle="x̂ = μ + Σ wᵢ uᵢ using the first k eigenfaces (stored crop of the chosen photo)">
      <PhotoPicker value={photo} onChange={setPhoto}>
        {single.data && <span className="muted small">{splitNote}</span>}
      </PhotoPicker>
      {error && <Alert kind="error">{error.message}</Alert>}
      <div className="range-row">
        <span className="small">k = 1</span>
        <input
          type="range"
          min={1}
          max={maxK}
          value={k}
          onChange={(e) => onKChange(parseInt(e.target.value, 10))}
          aria-label="Number of eigenfaces k"
        />
        <output aria-live="polite">k = {k}</output>
      </div>
      <div className="images images-recon">
        <ImageFrame src={single.data?.original} alt="Original face crop" pixelated caption="Original crop" />
        <ImageFrame src={current?.image} alt={`Reconstruction with k = ${current?.k ?? k}`} pixelated caption={caption} />
      </div>
      <h4 className="section-title">Fixed steps</h4>
      {strip.loading && <Spinner />}
      {strip.data && !strip.loading && <ReconstructionStrip data={strip.data} selectedK={k} onSelect={onKChange} />}
    </Card>
  )
}

import { useRef, useState } from 'react'
import { datasetSelection, parsePhotoName } from '../lib/dataset'
import { PhotoPicker } from './PhotoPicker'
import { useToast } from './toastContext'

/** @typedef {import('../lib/dataset').PhotoRef} PhotoRef */
/** @typedef {import('../types').ImageSelection} ImageSelection */

const MAX_BYTES = 10 * 1024 * 1024
const IMAGE_EXT = /\.(jpe?g|png|bmp|webp|tiff?)$/i
/** @type {PhotoRef} */
const DEFAULT_PHOTO = { subject: 's01', index: 1 }

/**
 * Returns an error message, or null when the file is an acceptable image.
 * @param {File} file
 * @returns {string | null}
 */
function validateImage(file) {
  if (!file.type.startsWith('image/') && !IMAGE_EXT.test(file.name)) return `"${file.name}" is not an image`
  if (file.size > MAX_BYTES) return 'Image is larger than 10 MB'
  return null
}

/**
 * Clickable / keyboard-accessible drop area that hands the chosen file to `onFile`.
 * @param {{ onFile: (file: File) => void, disabled?: boolean }} props
 */
function Dropzone({ onFile, disabled }) {
  const inputRef = useRef(null)
  const [dragging, setDragging] = useState(false)

  const openPicker = () => {
    if (!disabled) inputRef.current?.click()
  }
  const onKeyDown = (e) => {
    if (e.key !== 'Enter' && e.key !== ' ') return
    e.preventDefault()
    openPicker()
  }
  const onDragOver = (e) => {
    e.preventDefault()
    setDragging(true)
  }
  const onDrop = (e) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file && !disabled) onFile(file)
  }

  return (
    <div
      className={`dropzone ${dragging ? 'drag' : ''} ${disabled ? 'disabled' : ''}`}
      role="button"
      tabIndex={disabled ? -1 : 0}
      aria-disabled={disabled}
      aria-label="Upload an image: drop a file here or press Enter to browse"
      onClick={openPicker}
      onKeyDown={onKeyDown}
      onDragOver={onDragOver}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={(e) => {
          const file = e.target.files?.[0]
          if (file) onFile(file)
          e.target.value = ''
        }}
      />
      <div className="dz-icon" aria-hidden>
        {'⬆'}
      </div>
      <div>
        <strong>Drop an image</strong> or click to browse
      </div>
      <div className="muted small">jpg / png / webp / bmp, up to 10 MB</div>
    </div>
  )
}

/**
 * Image input: drag & drop / file picker, or a photo from the dataset.
 * @param {object} props
 * @param {ImageSelection | null} props.value
 * @param {(selection: ImageSelection) => void} props.onChange
 * @param {boolean} [props.disabled]
 */
export function ImageSource({ value, onChange, disabled }) {
  const toast = useToast()
  // the dropdowns follow the selected dataset photo; after an upload they keep the last pick
  const [lastPick, setLastPick] = useState(() => parsePhotoName(value?.datasetPath) ?? DEFAULT_PHOTO)
  const shownPick = parsePhotoName(value?.datasetPath) ?? lastPick

  const takeFile = (file) => {
    const problem = validateImage(file)
    if (problem) {
      toast.push(problem, 'error')
      return
    }
    onChange({ file, datasetPath: null, label: file.name })
  }

  const pickDataset = (photo) => {
    setLastPick(photo)
    onChange(datasetSelection(photo))
  }

  return (
    <div className="source">
      <Dropzone onFile={takeFile} disabled={disabled} />
      <div className="or">or pick a dataset photo</div>
      <PhotoPicker value={shownPick} onChange={pickDataset} disabled={disabled} showRandom />
      {value && <div className="muted small source-label">Selected: {value.label}</div>}
    </div>
  )
}

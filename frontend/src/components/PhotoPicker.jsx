import { PHOTO_INDICES, SUBJECTS, randomPhoto } from '../lib/dataset'
import { pad2 } from '../lib/format'

/** @type {import('../lib/dataset').PhotoRef} */
const FIRST_PHOTO = { subject: SUBJECTS[0], index: PHOTO_INDICES[0] }

/**
 * Person + photo dropdowns for choosing a dataset photo, with an optional "Random" button.
 * With `value` null both dropdowns show a placeholder; picking one of them fills the other
 * with its first entry.
 * @param {object} props
 * @param {import('../lib/dataset').PhotoRef | null} props.value
 * @param {(photo: import('../lib/dataset').PhotoRef) => void} props.onChange
 * @param {boolean} [props.disabled]
 * @param {boolean} [props.showRandom]
 * @param {import('react').ReactNode} [props.children] extra controls placed after the dropdowns
 */
export function PhotoPicker({ value, onChange, disabled, showRandom = false, children }) {
  const base = value ?? FIRST_PHOTO
  return (
    <div className="picker">
      <label>
        Person
        <select value={value?.subject ?? ''} disabled={disabled} onChange={(e) => onChange({ ...base, subject: e.target.value })}>
          {!value && (
            <option value="" disabled>
              Choose...
            </option>
          )}
          {SUBJECTS.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </label>
      <label>
        Photo
        <select
          value={value?.index ?? ''}
          disabled={disabled}
          onChange={(e) => onChange({ ...base, index: parseInt(e.target.value, 10) })}
        >
          {!value && (
            <option value="" disabled>
              Choose...
            </option>
          )}
          {PHOTO_INDICES.map((i) => (
            <option key={i} value={i}>
              {pad2(i)}
            </option>
          ))}
        </select>
      </label>
      {showRandom && (
        <button type="button" className="btn btn-ghost" disabled={disabled} onClick={() => onChange(randomPhoto())}>
          Random
        </button>
      )}
      {children}
    </div>
  )
}

import { PHOTO_INDICES, SUBJECTS, randomPhoto } from '../lib/dataset'
import { pad2 } from '../lib/format'

/**
 * Person + photo dropdowns for choosing a dataset photo, with an optional "Random" button.
 * @param {object} props
 * @param {import('../lib/dataset').PhotoRef} props.value
 * @param {(photo: import('../lib/dataset').PhotoRef) => void} props.onChange
 * @param {boolean} [props.disabled]
 * @param {boolean} [props.showRandom]
 * @param {import('react').ReactNode} [props.children] extra controls placed after the dropdowns
 */
export function PhotoPicker({ value, onChange, disabled, showRandom = false, children }) {
  return (
    <div className="picker">
      <label>
        Person
        <select value={value.subject} disabled={disabled} onChange={(e) => onChange({ ...value, subject: e.target.value })}>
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
          value={value.index}
          disabled={disabled}
          onChange={(e) => onChange({ ...value, index: parseInt(e.target.value, 10) })}
        >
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

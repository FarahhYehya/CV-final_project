import { useState } from 'react'
import { SUBJECTS } from '../../lib/dataset'
import { cellAlpha, rowShare } from '../../lib/charts'
import { pct } from '../../lib/format'

/** @typedef {{ r: number, c: number }} Cell row and column of one matrix cell */

/** @param {number} i row / column index -> subject name "s01".. */
const subjectName = (i) => SUBJECTS[i] ?? `#${i + 1}`

/**
 * Text above the matrix describing the hovered cell.
 * @param {{ cm: number[][], cell: Cell | null }} props
 */
function HoverInfo({ cm, cell }) {
  if (!cell) return <span className="muted">Hover a cell. Rows = true person, columns = predicted; darker = more photos.</span>
  const row = cm[cell.r]
  return (
    <>
      true <strong>{subjectName(cell.r)}</strong> {'→'} predicted <strong>{subjectName(cell.c)}</strong>:{' '}
      <strong>{row[cell.c]}</strong> photo(s) ({pct(rowShare(row, cell.c), 0)} of row)
    </>
  )
}

/**
 * Heatmap of the identification confusion matrix with row/column highlight on hover.
 * @param {{ cm: number[][] }} props
 */
export function ConfusionMatrix({ cm }) {
  const [hover, setHover] = useState(null) // hovered Cell, or null
  const max = Math.max(1, ...cm.flat())
  const isHighlighted = (r, c) => hover !== null && (hover.r === r || hover.c === c)

  return (
    <div>
      <div className="cm-info small" aria-live="polite">
        <HoverInfo cm={cm} cell={hover} />
      </div>
      <div className="cm-wrap">
        <div
          className="cm"
          style={{ gridTemplateColumns: `repeat(${cm.length}, minmax(6px, 1fr))` }}
          onMouseLeave={() => setHover(null)}
          role="img"
          aria-label={`Confusion matrix of ${cm.length} people`}
        >
          {cm.map((row, r) =>
            row.map((v, c) => (
              <div
                key={`${r}-${c}`}
                className={`cm-cell ${r === c ? 'diag' : ''} ${isHighlighted(r, c) ? 'hl' : ''}`}
                style={{ '--a': cellAlpha(v, max) }}
                onMouseEnter={() => setHover({ r, c })}
                title={`${subjectName(r)} → ${subjectName(c)}: ${v}`}
              />
            )),
          )}
        </div>
      </div>
      <div className="cm-legend small muted">
        <span>0</span>
        <span className="cm-ramp" />
        <span>{max}</span>
      </div>
    </div>
  )
}

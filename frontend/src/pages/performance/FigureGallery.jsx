import { useMemo } from 'react'
import { url } from '../../api'
import { groupFigures } from '../../lib/charts'

/**
 * Static PNG figures grouped by the script that wrote them; each opens full size in a new tab.
 * @param {{ figures: import('../../types').Figure[] }} props
 */
export function FigureGallery({ figures }) {
  const groups = useMemo(() => groupFigures(figures), [figures])
  if (!figures.length) return <p className="muted">No figures found.</p>

  return (
    <div className="stack">
      {groups.map(([group, list]) => (
        <div key={group}>
          <h4 className="section-title capitalize">
            {group} <span className="muted small">({list.length})</span>
          </h4>
          <div className="fig-grid">
            {list.map((f) => (
              <a key={f.url} className="fig" href={url(f.url)} target="_blank" rel="noreferrer" title={f.path}>
                <img src={url(f.url)} alt={`Figure ${f.name}`} loading="lazy" />
                <span>{f.file}</span>
              </a>
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

// Small presentational building blocks shared by all pages.

/** @typedef {import('react').ReactNode} ReactNode */

/**
 * Animated loading indicator with a text label.
 * @param {{ label?: string }} props
 */
export function Spinner({ label = 'Loading...' }) {
  return (
    <div className="spinner-wrap" role="status">
      <span className="spinner" aria-hidden />
      <span>{label}</span>
    </div>
  )
}

/**
 * Titled panel with optional subtitle and header actions.
 * @param {object} props
 * @param {ReactNode} [props.title]
 * @param {ReactNode} [props.subtitle]
 * @param {ReactNode} props.children
 * @param {ReactNode} [props.actions] buttons shown on the right of the header
 * @param {string} [props.className]
 */
export function Card({ title, subtitle, children, actions, className = '' }) {
  const hasHeader = Boolean(title || actions)
  return (
    <section className={`card ${className}`}>
      {hasHeader && (
        <header className="card-head">
          <div>
            {title && <h3>{title}</h3>}
            {subtitle && <p className="muted small">{subtitle}</p>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  )
}

/**
 * Key figure tile: label, big value, optional hint.
 * @param {{ label: string, value: ReactNode, hint?: ReactNode }} props
 */
export function Kpi({ label, value, hint }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}</div>
      {hint && <div className="kpi-hint">{hint}</div>}
    </div>
  )
}

/**
 * Image with caption; shows `empty` when there is no source.
 * @param {object} props
 * @param {string | null | undefined} props.src
 * @param {string} props.alt
 * @param {ReactNode} [props.caption]
 * @param {boolean} [props.pixelated] keep hard pixel edges when the image is scaled up
 * @param {ReactNode} [props.empty] shown instead of the image when `src` is empty
 */
export function ImageFrame({ src, alt, caption, pixelated = false, empty }) {
  return (
    <figure className="frame">
      <div className={`frame-box ${pixelated ? 'pixelated' : ''}`}>
        {src ? <img src={src} alt={alt} /> : <div className="frame-empty">{empty ?? 'No image'}</div>}
      </div>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  )
}

/** @typedef {'good' | 'bad' | 'warn' | 'neutral' | 'info'} BadgeKind */

/**
 * Small coloured pill.
 * @param {{ kind?: BadgeKind, children: ReactNode }} props
 */
export function Badge({ kind = 'neutral', children }) {
  return <span className={`badge badge-${kind}`}>{children}</span>
}

/**
 * Inline message box.
 * @param {{ kind: 'error' | 'warn' | 'info', children: ReactNode }} props
 */
export function Alert({ kind, children }) {
  return (
    <div className={`alert alert-${kind}`} role={kind === 'error' ? 'alert' : undefined}>
      {children}
    </div>
  )
}

/**
 * Checkbox styled as a toggle switch; the children are its label.
 * @param {object} props
 * @param {boolean} props.checked
 * @param {(checked: boolean) => void} props.onChange
 * @param {boolean} [props.disabled]
 * @param {ReactNode} props.children
 */
export function Switch({ checked, onChange, disabled, children }) {
  return (
    <label className="switch">
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="slider" aria-hidden />
      {children}
    </label>
  )
}

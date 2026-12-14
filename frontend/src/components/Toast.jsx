import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ToastContext } from './toastContext'

/** @typedef {import('./toastContext').ToastKind} ToastKind */

/** @typedef {{ id: number, kind: ToastKind, message: string }} Toast */

const MAX_VISIBLE = 4
const DURATION_MS = { error: 7000, success: 4000, info: 4000 }
const ICON = { error: '!', success: '✓', info: 'i' }

/**
 * Provides `useToast()` and renders the toast stack (an ARIA live region).
 * @param {{ children: import('react').ReactNode }} props
 */
export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]) // Toast[], oldest first
  const nextId = useRef(1)
  const timers = useRef(new Set())

  const dismiss = useCallback((id) => setToasts((list) => list.filter((t) => t.id !== id)), [])

  const push = useCallback(
    (message, kind = 'info') => {
      const id = nextId.current++
      setToasts((list) => [...list.slice(-(MAX_VISIBLE - 1)), { id, kind, message }])
      const timer = window.setTimeout(() => {
        timers.current.delete(timer)
        dismiss(id)
      }, DURATION_MS[kind])
      timers.current.add(timer)
    },
    [dismiss],
  )

  // clear pending timers on unmount
  useEffect(() => {
    const pending = timers.current
    return () => pending.forEach((t) => window.clearTimeout(t))
  }, [])

  /** @type {import('./toastContext').ToastApi} */
  const api = useMemo(
    () => ({ push, error: (e) => push(e instanceof Error ? e.message : String(e), 'error') }),
    [push],
  )

  return (
    <ToastContext.Provider value={api}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {toasts.map((t) => (
          <div key={t.id} className={`toast toast-${t.kind}`}>
            <span className="toast-icon" aria-hidden>
              {ICON[t.kind]}
            </span>
            <span className="toast-msg">{t.message}</span>
            <button type="button" className="toast-close" onClick={() => dismiss(t.id)} aria-label="Dismiss notification">
              {'×'}
            </button>
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  )
}

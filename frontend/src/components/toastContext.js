import { createContext, useContext } from 'react'

/** @typedef {'error' | 'success' | 'info'} ToastKind */

/**
 * @typedef {object} ToastApi
 * @property {(message: string, kind?: ToastKind) => void} push Shows a message for a few seconds (errors stay longer).
 * @property {(e: unknown) => void} error Shows any thrown value as an error toast.
 */

/** Holds the ToastApi; null outside <ToastProvider>. */
export const ToastContext = createContext(null)

/**
 * Access the toast queue; must be used inside <ToastProvider>.
 * @returns {ToastApi}
 */
export function useToast() {
  const ctx = useContext(ToastContext)
  if (!ctx) throw new Error('useToast must be used inside <ToastProvider>')
  return ctx
}

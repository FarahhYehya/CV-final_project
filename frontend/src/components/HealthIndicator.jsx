import { useEffect, useState } from 'react'
import { api } from '../api'

const POLL_MS = 15000

/**
 * Backend connection state: still connecting, unreachable, or up with its health report.
 * @typedef {{ state: 'pending' } | { state: 'down' } | { state: 'up', health: import('../types').Health }} Connection
 */

/**
 * Polls GET /api/health every 15 s.
 * @returns {Connection}
 */
function useHealth() {
  const [connection, setConnection] = useState({ state: 'pending' })
  useEffect(() => {
    let current = null // AbortController of the request in flight
    const check = () => {
      current?.abort()
      const controller = new AbortController()
      current = controller
      const settle = (next) => {
        if (!controller.signal.aborted) setConnection(next)
      }
      api.health(controller.signal).then(
        (health) => settle({ state: 'up', health }),
        () => settle({ state: 'down' }),
      )
    }
    check()
    const timer = window.setInterval(check, POLL_MS)
    return () => {
      current?.abort()
      window.clearInterval(timer)
    }
  }, [])
  return connection
}

/**
 * CSS class, short label and tooltip for a connection state.
 * @param {Connection} c
 * @returns {{ css: string, label: string, title: string }}
 */
function describe(c) {
  if (c.state === 'pending') return { css: 'pending', label: 'API...', title: 'Connecting...' }
  if (c.state === 'down') return { css: 'down', label: 'API offline', title: 'Backend unreachable' }
  const h = c.health
  if (!h.models_loaded) return { css: 'pending', label: 'API...', title: h.load_error ?? 'Models not loaded' }
  return { css: 'ok', label: 'API online', title: `Backend OK - k = ${h.k}, ${h.n_faces} faces` }
}

/** Coloured dot in the top bar showing whether the backend is reachable and its models loaded. */
export function HealthIndicator() {
  const { css, label, title } = describe(useHealth())
  return (
    <span className={`health ${css}`} title={title}>
      <span className="dot" aria-hidden />
      {label}
    </span>
  )
}

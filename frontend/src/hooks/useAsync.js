import { useCallback, useEffect, useState } from 'react'
import { isAbortError } from '../api'

/**
 * Loads data; must honour the signal so stale requests can be cancelled.
 * @template T
 * @typedef {(signal: AbortSignal) => Promise<T>} Loader
 */

/**
 * @template T
 * @typedef {object} AsyncState
 * @property {T | null} data Latest successful result. Kept while a newer request is loading (check `loading`).
 * @property {Error | null} error Error of the current request, if it failed.
 * @property {boolean} loading
 * @property {() => void} reload Runs the loader again.
 */

const toError = (e) => (e instanceof Error ? e : new Error(String(e)))

/**
 * Runs `loader` whenever it changes (memoise it with useCallback) and aborts the previous
 * request, so a slow old response can never overwrite a newer one. Pass null to load nothing.
 * `loading` is derived (the settled result belongs to an older loader), so no setState
 * happens synchronously inside the effect.
 * @template T
 * @param {Loader<T> | null} loader
 * @returns {AsyncState<T>}
 */
export function useAsync(loader) {
  const [version, setVersion] = useState(0)
  // the last finished request: which loader / version produced it, and its result
  const [settled, setSettled] = useState({ loader: null, version: -1, data: null, error: null })

  useEffect(() => {
    if (!loader) return
    const controller = new AbortController()
    const settle = (data, error) => {
      if (!controller.signal.aborted) setSettled({ loader, version, data, error })
    }
    loader(controller.signal).then(
      (data) => settle(data, null),
      (error) => {
        if (!isAbortError(error)) settle(null, toError(error))
      },
    )
    return () => controller.abort()
  }, [loader, version])

  const reload = useCallback(() => setVersion((v) => v + 1), [])
  const isCurrent = settled.loader === loader && settled.version === version

  if (!loader) return { data: null, error: null, loading: false, reload }
  return {
    data: settled.data,
    error: isCurrent ? settled.error : null,
    loading: !isCurrent,
    reload,
  }
}

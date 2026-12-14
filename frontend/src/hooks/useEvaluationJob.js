import { useCallback, useEffect, useState } from 'react'
import { api } from '../api'
import { useToast } from '../components/toastContext'

const POLL_MS = 3000

/**
 * Tracks the backend's background evaluation job: reads its status once, polls while it is
 * running, and calls `onFinished` when it completes successfully.
 * @param {() => void} onFinished
 * @returns {{ status: import('../types').EvalStatus | null, running: boolean, start: () => Promise<void> }}
 */
export function useEvaluationJob(onFinished) {
  const toast = useToast()
  const [status, setStatus] = useState(null)
  const running = status?.status === 'running'

  useEffect(() => {
    const controller = new AbortController()
    api.evalStatus(controller.signal).then(setStatus, () => undefined)
    return () => controller.abort()
  }, [])

  useEffect(() => {
    if (!running) return
    let active = true
    const poll = async () => {
      const next = await api.evalStatus().catch(() => null)
      if (!active || !next) return
      setStatus(next)
      if (next.status === 'done') {
        toast.push('Evaluation finished', 'success')
        onFinished()
      }
      if (next.status === 'error') toast.push('Evaluation failed - see details', 'error')
    }
    const timer = window.setInterval(poll, POLL_MS)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [running, onFinished, toast])

  const start = useCallback(async () => {
    try {
      const res = await api.runEvaluation()
      setStatus(res)
      toast.push(res.message, 'info')
    } catch (e) {
      toast.error(e)
    }
  }, [toast])

  return { status, running, start }
}

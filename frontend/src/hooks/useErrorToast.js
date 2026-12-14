import { useEffect } from 'react'
import { useToast } from '../components/toastContext'

/**
 * Shows an error toast each time `error` changes to a new non-null error.
 * @param {Error | null} error
 */
export function useErrorToast(error) {
  const toast = useToast()
  useEffect(() => {
    if (error) toast.error(error)
  }, [error, toast])
}

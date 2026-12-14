import { useEffect, useState } from 'react'

/** @typedef {'light' | 'dark'} Theme */

const STORAGE_KEY = 'theme'

/**
 * Saved theme, else the OS preference.
 * @returns {Theme}
 */
function initialTheme() {
  const saved = localStorage.getItem(STORAGE_KEY)
  if (saved === 'light' || saved === 'dark') return saved
  return window.matchMedia?.('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'
}

/**
 * Light / dark theme stored in localStorage and applied as <html data-theme>.
 * @returns {[Theme, () => void]} the current theme and a function that flips it
 */
export function useTheme() {
  const [theme, setTheme] = useState(initialTheme)
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    localStorage.setItem(STORAGE_KEY, theme)
  }, [theme])
  const toggle = () => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))
  return [theme, toggle]
}

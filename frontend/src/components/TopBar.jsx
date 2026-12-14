import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import { useTheme } from '../hooks/useTheme'
import { HealthIndicator } from './HealthIndicator'

const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/dataset', label: 'Dataset' },
  { to: '/detect', label: 'Detection' },
  { to: '/recognize', label: 'Recognition' },
  { to: '/eigenfaces', label: 'Eigenfaces' },
  { to: '/performance', label: 'Performance & ROC' },
]

/** Header: brand, page navigation (collapsible on phones), backend status and theme toggle. */
export function TopBar() {
  const [theme, toggleTheme] = useTheme()
  const [menuOpen, setMenuOpen] = useState(false)
  const themeLabel = theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'

  return (
    <header className="topbar">
      <div className="brand">
        <span className="logo" aria-hidden>
          {'◉'}
        </span>
        <div>
          <div className="brand-title">Eigenface Studio</div>
          <div className="brand-sub">CV Final Project - Georgia Tech faces</div>
        </div>
      </div>
      <button
        type="button"
        className="menu-btn"
        onClick={() => setMenuOpen((open) => !open)}
        aria-label="Toggle navigation"
        aria-expanded={menuOpen}
        aria-controls="main-nav"
      >
        {'☰'}
      </button>
      <nav id="main-nav" className={`nav ${menuOpen ? 'open' : ''}`} aria-label="Main">
        {NAV.map((n) => (
          <NavLink
            key={n.to}
            to={n.to}
            end={n.end}
            className={({ isActive }) => (isActive ? 'active' : '')}
            onClick={() => setMenuOpen(false)}
          >
            {n.label}
          </NavLink>
        ))}
      </nav>
      <div className="top-actions">
        <HealthIndicator />
        <button type="button" className="btn btn-ghost icon-btn" onClick={toggleTheme} aria-label={themeLabel} title={themeLabel}>
          {theme === 'dark' ? '☀' : '☾'}
        </button>
      </div>
    </header>
  )
}

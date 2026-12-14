import { BrowserRouter, Route, Routes } from 'react-router-dom'
import { ToastProvider } from './components/Toast'
import { TopBar } from './components/TopBar'
import Dataset from './pages/Dataset'
import Detection from './pages/Detection'
import Eigenfaces from './pages/Eigenfaces'
import Overview from './pages/Overview'
import Performance from './pages/Performance'
import Recognition from './pages/Recognition'

/** App shell: router, toasts, top bar and one route per page. */
export default function App() {
  return (
    <BrowserRouter>
      <ToastProvider>
        <div className="layout">
          <TopBar />
          <main className="content">
            <Routes>
              <Route path="/" element={<Overview />} />
              <Route path="/dataset" element={<Dataset />} />
              <Route path="/detect" element={<Detection />} />
              <Route path="/recognize" element={<Recognition />} />
              <Route path="/eigenfaces" element={<Eigenfaces />} />
              <Route path="/performance" element={<Performance />} />
              <Route path="*" element={<div className="card">Page not found.</div>} />
            </Routes>
          </main>
          <footer className="footer muted small">
            Face detection (skin + edge templates) - PCA / eigenfaces - ROC evaluation. Backend: FastAPI, frontend: React + Vite.
          </footer>
        </div>
      </ToastProvider>
    </BrowserRouter>
  )
}

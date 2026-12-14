import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'

// Dev server proxies /api and /static to the FastAPI backend (default http://127.0.0.1:8000).
// Override the proxy target with VITE_PROXY_TARGET, or bypass the proxy entirely with
// VITE_API_URL (absolute backend URL used by the browser, see src/api.js).
// host 127.0.0.1: Vite's default "localhost" may bind to IPv6 ::1 only on Windows, which breaks
// http://127.0.0.1:5173 (the URL start_app.ps1 opens and the docs give).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const target = env.VITE_PROXY_TARGET || 'http://127.0.0.1:8000'
  return {
    plugins: [react()],
    server: {
      host: '127.0.0.1',
      port: 5173,
      proxy: {
        '/api': { target, changeOrigin: true },
        '/static': { target, changeOrigin: true },
      },
    },
    preview: { host: '127.0.0.1' },
    build: { chunkSizeWarningLimit: 1200 },
  }
})

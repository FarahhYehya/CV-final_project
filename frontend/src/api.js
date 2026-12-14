// Client for the FastAPI backend (backend/main.py). The response shapes are documented as
// JSDoc typedefs in ./types.js.
// VITE_API_URL = absolute backend origin (e.g. http://127.0.0.1:8000). Empty -> same origin
// (the Vite dev server proxies /api and /static to the backend).

/** @typedef {import('./types').ImageInput} ImageInput */

const API_BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/$/, '')

/**
 * Turns a backend path ("/api/...", "/static/...") into a URL; data: and absolute URLs pass through.
 * @param {string} path
 * @returns {string}
 */
export function url(path) {
  const isAbsolute = path.startsWith('http') || path.startsWith('data:')
  return isAbsolute ? path : API_BASE + path
}

/** Error with the HTTP status (0 = backend unreachable) and the backend's `detail` message. */
export class ApiError extends Error {
  /**
   * @param {number} status
   * @param {string} message
   */
  constructor(status, message) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

/**
 * True for errors caused by aborting a request (component unmounted or input changed).
 * @param {unknown} error
 * @returns {boolean}
 */
export function isAbortError(error) {
  return error instanceof DOMException && error.name === 'AbortError'
}

/**
 * Reads FastAPI's `{"detail": ...}` error body, falling back to the status line.
 * @param {Response} res
 * @returns {Promise<string>}
 */
async function errorMessage(res) {
  const fallback = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (!body?.detail) return fallback
    return typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
  } catch {
    return fallback
  }
}

/**
 * fetch() + JSON parsing; throws ApiError for network failures and non-2xx answers.
 * @param {string} path
 * @param {RequestInit} [init]
 * @returns {Promise<any>} the parsed JSON body
 */
async function request(path, init) {
  let res
  try {
    res = await fetch(url(path), init)
  } catch (error) {
    if (isAbortError(error)) throw error
    throw new ApiError(0, 'Cannot reach the backend - is uvicorn running (default port 8000)?')
  }
  if (!res.ok) throw new ApiError(res.status, await errorMessage(res))
  return res.json()
}

/**
 * Multipart body: the uploaded file or the dataset path, plus the non-empty extra fields.
 * @param {ImageInput} input
 * @param {Record<string, string | number | boolean | null | undefined>} extra
 * @returns {FormData}
 */
function buildForm(input, extra) {
  const form = new FormData()
  if (input.file) form.append('file', input.file)
  else if (input.datasetPath) form.append('dataset_path', input.datasetPath)
  for (const [key, value] of Object.entries(extra)) {
    if (value !== undefined && value !== null) form.append(key, String(value))
  }
  return form
}

/**
 * @typedef {object} RecognizeOptions
 * @property {boolean} grayscale
 * @property {number | null} threshold null = ask the backend for no threshold (the UI applies its own)
 * @property {number} [topK]
 */

/**
 * Every endpoint the frontend uses. All accept an optional AbortSignal.
 * Each resolves to the response type named in its comment (see ./types.js).
 */
export const api = {
  /** @returns {Promise<import('./types').Health>} */
  health: (signal) => request('/api/health', { signal }),

  /** @returns {Promise<import('./types').SubjectList>} */
  subjects: (signal) => request('/api/dataset/subjects', { signal }),

  /** @returns {Promise<import('./types').SubjectDetail>} */
  subject: (subject, signal) =>
    request(`/api/dataset/subjects/${encodeURIComponent(subject)}`, { signal }),

  /** @returns {Promise<import('./types').DetectResult>} */
  detect: (input, grayscale, signal) =>
    request('/api/detect', { method: 'POST', body: buildForm(input, { grayscale }), signal }),

  /**
   * @param {ImageInput} input
   * @param {RecognizeOptions} opts
   * @param {AbortSignal} [signal]
   * @returns {Promise<import('./types').RecognizeResult>}
   */
  recognize: (input, opts, signal) => {
    const body = buildForm(input, {
      grayscale: opts.grayscale,
      threshold: opts.threshold,
      no_threshold: opts.threshold === null ? true : undefined,
      top_k: opts.topK ?? 5,
    })
    return request('/api/recognize', { method: 'POST', body, signal })
  },

  /** @returns {Promise<import('./types').ModelInfo>} */
  modelInfo: (signal) => request('/api/model/info', { signal }),

  /**
   * @param {string} subject
   * @param {number} index
   * @param {number[]} ks
   * @param {AbortSignal} [signal]
   * @returns {Promise<import('./types').Reconstruction>}
   */
  reconstruct: (subject, index, ks, signal) => {
    const query = new URLSearchParams({ subject, index: String(index), k: ks.join(',') })
    return request(`/api/model/reconstruct?${query}`, { signal })
  },

  /** @returns {Promise<import('./types').Metrics>} */
  performance: (signal) => request('/api/performance', { signal }),

  /** @returns {Promise<import('./types').EvalRunResponse>} */
  runEvaluation: () => request('/api/performance/run', { method: 'POST' }),

  /** @returns {Promise<import('./types').EvalStatus>} */
  evalStatus: (signal) => request('/api/performance/status', { signal }),

  /** @returns {Promise<import('./types').FigureList>} */
  figures: (signal) => request('/api/figures', { signal }),
}

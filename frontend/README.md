# Eigenface Studio - frontend

React 19 + Vite single-page app in plain JavaScript (`.js` / `.jsx`, types documented with JSDoc) for the FastAPI backend in `../backend`
(see `../APP_README.md` for the full app and API description).

## Scripts

| Command | What it does |
|---|---|
| `npm run dev` | Vite dev server on http://127.0.0.1:5173 (proxies `/api` and `/static` to the backend) |
| `npm run build` | Production build to `dist/` |
| `npm run lint` | oxlint (React and oxc rules, see `.oxlintrc.json`) |
| `npm test` | Vitest unit tests for the pure helpers in `src/lib` |

Environment: `VITE_PROXY_TARGET` (dev proxy target, default `http://127.0.0.1:8000`),
`VITE_API_URL` (absolute backend origin used by the browser instead of the proxy).

## Layout

```
src/
  api.js            fetch client; every call accepts an AbortSignal
  types.js          JSDoc @typedef of every endpoint response (documentation only, no runtime code)
  theme.js          chart colours (CSS variables) and shared axis helpers
  lib/              pure functions (formatting, dataset names, chart data, thresholds) + *.test.js
  hooks/            useAsync (abortable loader), useDebouncedValue, useTheme, useImageAnalysis, ...
  components/       TopBar, HealthIndicator, Toast, ImageSource, PhotoPicker, ui (Card, Kpi, ...)
  pages/            one file per route; larger pages keep their parts in a sub-folder
                    (recognition/, eigenfaces/, performance/)
```

Data loading goes through `useAsync(loader)`: the loader is memoised with `useCallback`, and a
new loader aborts the previous request, so a slow response for an old photo can never replace
the result for the current one.

import { ImageSource } from '../components/ImageSource'
import { Badge, Card, ImageFrame, Kpi, Spinner, Switch } from '../components/ui'
import { useDetection, useImageInput } from '../hooks/useImageAnalysis'
import { ms, num } from '../lib/format'

/** @typedef {import('../types').DetectResult} DetectResult */

/**
 * Face box as "x, y, w, h", or "-" when no face was found.
 * @param {DetectResult} r
 * @returns {string}
 */
function formatBox(r) {
  return r.box ? `${r.box.x}, ${r.box.y}, ${r.box.w}, ${r.box.h}` : '-'
}

/**
 * KPI tiles, input / annotated / crop images and the score breakdown.
 * @param {{ res: DetectResult, stale: boolean }} props `stale` fades the images while a new request runs
 */
function DetectionResult({ res, stale }) {
  return (
    <>
      <div className="kpis kpis-4">
        <Kpi label="Score" value={num(res.score, 3)} hint={`threshold ${res.min_score}`} />
        <Kpi label="Time" value={ms(res.timing_ms)} hint="detector only" />
        <Kpi label="Method" value={res.method ?? '-'} hint={res.color_input ? 'colour input' : 'grayscale input'} />
        <Kpi
          label="Image"
          value={`${res.image_size.width}×${res.image_size.height}`}
          hint={res.box ? `box ${res.box.w}×${res.box.h}` : 'no box'}
        />
      </div>
      <div className={`images ${stale ? 'stale' : ''}`}>
        <ImageFrame src={res.original} alt="Input image" caption={res.grayscale ? 'Input (converted to grayscale)' : 'Input'} />
        <ImageFrame src={res.annotated} alt="Input with the detected face box" caption="Detected box" />
        <ImageFrame src={res.face} alt="Normalised face crop" pixelated caption="100×100 normalised crop" empty="No face detected" />
      </div>
      <details className="details">
        <summary>Score breakdown</summary>
        <table className="table">
          <tbody>
            <tr><td>Edge (HOG) NCC</td><td>{num(res.hog, 3)}</td></tr>
            <tr><td>Brightness NCC with mean face</td><td>{num(res.ncc, 3)}</td></tr>
            <tr><td>Face-like skin regions</td><td>{res.n_skin_regions}</td></tr>
            <tr><td>Box (x, y, w, h)</td><td>{formatBox(res)}</td></tr>
            {res.dataset_path && <tr><td>Dataset photo</td><td>{res.dataset_path}</td></tr>}
          </tbody>
        </table>
      </details>
    </>
  )
}

/**
 * Header badge of the Result card: a spinner while busy, else found / not found.
 * @param {DetectResult | null} res
 * @param {boolean} busy
 */
function resultBadge(res, busy) {
  if (busy) return <Spinner label="Detecting..." />
  if (!res) return null
  return res.found ? <Badge kind="good">face found</Badge> : <Badge kind="bad">no face</Badge>
}

/** Face detection on an uploaded or dataset photo, optionally converted to grayscale. */
export default function Detection() {
  const { selection, setSelection, grayscale, setGrayscale } = useImageInput()
  const { data: res, loading } = useDetection(selection, grayscale)

  return (
    <div className="page">
      <div className="page-head">
        <h1>Face detection</h1>
        <p className="muted">
          Skin segmentation (colour photos only) + multi-scale edge-direction template matching. Score = edge NCC + 0.2
          {'·'}skin + 0.2{'·'}brightness NCC; below 0.5 means &quot;no face&quot;.
        </p>
      </div>
      <div className="split">
        <Card title="Input">
          <ImageSource value={selection} onChange={setSelection} />
          <Switch checked={grayscale} onChange={setGrayscale}>
            Convert to grayscale first (detector then uses edges only, no skin)
          </Switch>
        </Card>
        <Card title="Result" actions={resultBadge(res, loading)}>
          {!selection && <p className="muted">Choose a dataset photo or upload an image to run the detector.</p>}
          {!res && loading && <Spinner label="Running detector..." />}
          {res && <DetectionResult res={res} stale={loading} />}
        </Card>
      </div>
    </div>
  )
}

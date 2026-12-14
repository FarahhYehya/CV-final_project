import { Link } from 'react-router-dom'
import { Alert, ImageFrame, Kpi } from '../../components/ui'
import { ms, num, pct } from '../../lib/format'
import { isUnknown } from '../../lib/recognition'
import { MatchList } from './MatchList'
import { Verdict } from './Verdict'
import { WeightsChart } from './WeightsChart'

/**
 * Everything shown for a recognized face (only rendered when a face was found).
 * @param {object} props
 * @param {import('../../types').RecognizeResult} props.res
 * @param {number | null} props.threshold
 * @param {number} props.scale distance-bar scale
 * @param {boolean} props.stale
 */
export function RecognitionResult({ res, threshold, scale, stale }) {
  const unknown = isUnknown(res.distance, threshold)
  const totalMs = res.timing_ms + (res.recognition_ms ?? 0)

  return (
    <div className={stale ? 'stale' : ''}>
      <Verdict res={res} threshold={threshold} unknown={unknown} />
      {res.in_training_set && (
        <Alert kind="info">
          This dataset photo is part of the training gallery, so its own copy matches with distance ~0. Pick a{' '}
          <Link to="/dataset">test photo</Link> for a fair demo.
        </Alert>
      )}
      <div className="kpis kpis-4">
        <Kpi label="k (eigenfaces)" value={res.k} />
        <Kpi label="Detector score" value={num(res.score, 3)} />
        <Kpi label="Reconstruction error" value={pct(res.reconstruction_error, 0)} hint="|x - x̂| / |x|" />
        <Kpi label="Time" value={ms(totalMs)} hint="detect + recognize" />
      </div>

      <h4 className="section-title">Top-{res.top_matches.length} people (nearest training face of each)</h4>
      <MatchList matches={res.top_matches} threshold={threshold} scale={scale} />

      <div className="grid grid-2 mt">
        <div>
          <h4 className="section-title">Face vs. its eigenface reconstruction</h4>
          <div className="images images-2">
            <ImageFrame src={res.face} alt="Detected face crop" pixelated caption="Detected crop" />
            <ImageFrame src={res.reconstruction} alt="Eigenface reconstruction" pixelated caption={`Reconstruction, k = ${res.k}`} />
          </div>
        </div>
        <div>
          <h4 className="section-title">Projection weights (first {res.weights.length} eigenfaces)</h4>
          <WeightsChart weights={res.weights} />
        </div>
      </div>
    </div>
  )
}

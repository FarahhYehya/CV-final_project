import { ImageSource } from '../components/ImageSource'
import { Alert, Card, Spinner, Switch } from '../components/ui'
import { useImageInput, useRecognition } from '../hooks/useImageAnalysis'
import { useRecognitionThreshold } from '../hooks/useRecognitionThreshold'
import { distanceScale } from '../lib/recognition'
import { RecognitionResult } from './recognition/RecognitionResult'
import { ThresholdCard } from './recognition/ThresholdCard'

/** Eigenface recognition with a client-side unknown-person threshold. */
export default function Recognition() {
  const { selection, setSelection, grayscale, setGrayscale } = useImageInput()
  const { data: res, loading } = useRecognition(selection, grayscale)
  const threshold = useRecognitionThreshold()
  const scale = distanceScale(threshold.defaults.max, (res?.top_matches ?? []).map((m) => m.distance))

  return (
    <div className="page">
      <div className="page-head">
        <h1>Face recognition (eigenfaces)</h1>
        <p className="muted">
          The detected face is projected onto the first k eigenfaces and compared with every training face (Euclidean
          distance in face space). If the nearest one is farther than the threshold the person is reported as unknown.
        </p>
      </div>
      <div className="split">
        <div className="stack">
          <Card title="Input">
            <ImageSource value={selection} onChange={setSelection} />
            <Switch checked={grayscale} onChange={setGrayscale}>
              Convert to grayscale first
            </Switch>
          </Card>
          <ThresholdCard threshold={threshold} max={scale} />
        </div>

        <Card title="Result" actions={loading ? <Spinner label="Recognizing..." /> : null}>
          {!selection && <p className="muted">Choose a dataset photo or upload an image to run the recognizer.</p>}
          {!res && loading && <Spinner label="Running detector + recognizer..." />}
          {res && !res.found && (
            <Alert kind="warn">No face detected in this image - nothing to recognize. Try another photo or turn grayscale off.</Alert>
          )}
          {res?.found && <RecognitionResult res={res} threshold={threshold.active} scale={scale} stale={loading} />}
        </Card>
      </div>
    </div>
  )
}

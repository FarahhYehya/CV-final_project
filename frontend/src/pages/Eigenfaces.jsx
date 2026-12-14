import { useState } from 'react'
import { api } from '../api'
import { Alert, Card, Spinner } from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { useInitialPhoto } from '../hooks/useInitialPhoto'
import { ModelOverview } from './eigenfaces/ModelOverview'
import { ReconstructionCard } from './eigenfaces/ReconstructionCard'
import { VarianceChart } from './eigenfaces/VarianceChart'

const DEFAULT_PHOTO = { subject: 's03', index: 12 }
const DEFAULT_K = 50
const FALLBACK_MAX_K = 499

/** The PCA model: mean face, eigenfaces, explained variance and interactive reconstruction. */
export default function Eigenfaces() {
  const initialPhoto = useInitialPhoto(DEFAULT_PHOTO)
  const info = useAsync(api.modelInfo)
  const [k, setK] = useState(DEFAULT_K)
  const model = info.data

  return (
    <div className="page">
      <div className="page-head">
        <h1>Eigenfaces</h1>
        <p className="muted">
          The training faces (100{'×'}100 = 10 000 pixels) are centred on the mean face; the eigenvectors of the small
          N{'×'}N matrix A A{'ᵀ'} give the eigenfaces (Turk & Pentland trick).
        </p>
      </div>
      {info.loading && <Spinner label="Loading model..." />}
      {info.error && <Alert kind="error">{info.error.message}</Alert>}
      {model && <ModelOverview info={model} />}
      {model && <VarianceChart info={model} sliderK={k} />}

      <ReconstructionCard initialPhoto={initialPhoto} k={k} maxK={model?.n_components ?? FALLBACK_MAX_K} onKChange={setK} />

      {model?.summary && (
        <Card title="summary.txt" subtitle="output/pca/summary.txt written by run_pca.py">
          <pre className="pre">{model.summary}</pre>
        </Card>
      )}
    </div>
  )
}

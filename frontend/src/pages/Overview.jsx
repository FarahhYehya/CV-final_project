import { Link } from 'react-router-dom'
import { api } from '../api'
import { Alert, Badge, Card, Spinner } from '../components/ui'
import { useAsync } from '../hooks/useAsync'

/** @typedef {import('../types').Health} Health */

const STEPS = [
  { title: 'Photo', text: 'RGB or grayscale, any size' },
  { title: 'Skin mask', text: 'YCrCb + HSV ranges, morphology, connected components' },
  { title: 'Edge templates', text: 'HOG-style NCC over an image pyramid, 3 learned templates' },
  { title: 'Crop 100x100', text: 'grayscale, zero mean / unit std' },
  { title: 'PCA projection', text: 'w = (x - μ) Uₖ, k eigenfaces' },
  { title: 'Nearest neighbour', text: 'Euclidean distance to training faces + threshold' },
  { title: 'Evaluation', text: 'rank-1, CMC, ROC / AUC / EER' },
]

/**
 * One assignment item on the landing page.
 * @typedef {object} Item
 * @property {string} title
 * @property {string} text
 * @property {string} to page the main button opens
 * @property {string} cta main button text
 * @property {{ to: string, label: string }} [extra] optional second button
 * @property {(h: Health) => import('react').ReactNode} status status badge, given the backend health
 */

/** @type {Item[]} */
const ITEMS = [
  {
    title: 'Georgia Tech face dataset',
    text: '50 people × 15 colour photos (640×480). Browse every person and send any photo to the detector or recognizer.',
    to: '/dataset',
    cta: 'Browse dataset',
    status: (h) => (h.n_subjects ? <Badge kind="good">{h.n_subjects} people loaded</Badge> : <Badge kind="bad">dataset missing</Badge>),
  },
  {
    title: 'Face detection (colour or grayscale)',
    text: 'No pre-trained detector: skin segmentation + edge-direction template matching learned by averaging. Toggle grayscale to see it work without colour.',
    to: '/detect',
    cta: 'Try detection',
    status: (h) => (h.models_loaded ? <Badge kind="good">detector ready</Badge> : <Badge kind="bad">not loaded</Badge>),
  },
  {
    title: 'PCA / eigenface recognition',
    text: 'Turk & Pentland eigenfaces from scratch in NumPy, nearest neighbour in face space, unknown-person threshold.',
    to: '/recognize',
    cta: 'Try recognition',
    extra: { to: '/eigenfaces', label: 'Explore eigenfaces' },
    status: (h) =>
      h.models_loaded ? <Badge kind="good">k = {h.k}, {h.n_train} training faces</Badge> : <Badge kind="bad">not loaded</Badge>,
  },
  {
    title: 'Performance report + ROC',
    text: 'Rank-1 accuracy, CMC, precision / recall / F1, confusion matrix, verification ROC with AUC and EER, per-k comparison.',
    to: '/performance',
    cta: 'Open report',
    status: (h) => (h.metrics_available ? <Badge kind="good">metrics available</Badge> : <Badge kind="warn">not generated yet</Badge>),
  },
]

/**
 * One assignment item with its live status and links.
 * @param {{ item: Item, n: number, health: Health | null }} props
 */
function ItemCard({ item, n, health }) {
  return (
    <Card className="item-card">
      <div className="item-head">
        <span className="item-num">{n}</span>
        <h3>{item.title}</h3>
      </div>
      <p className="muted">{item.text}</p>
      <div className="item-foot">
        <div>{health && item.status(health)}</div>
        <div className="row gap">
          {item.extra && (
            <Link className="btn btn-ghost" to={item.extra.to}>
              {item.extra.label}
            </Link>
          )}
          <Link className="btn" to={item.to}>
            {item.cta} {'→'}
          </Link>
        </div>
      </div>
    </Card>
  )
}

/** Landing page: the four assignment items with backend status, and the pipeline overview. */
export default function Overview() {
  const health = useAsync(api.health)

  return (
    <div className="page">
      <div className="hero">
        <h1>Face detection & eigenface recognition</h1>
        <p className="muted">
          Interactive demo of the Computer Vision final project: every assignment item below is live and backed by the
          project&apos;s own Python modules (<code>detector.py</code>, <code>pca_recognizer.py</code>).
        </p>
      </div>
      {health.loading && <Spinner label="Checking backend..." />}
      {health.error && <Alert kind="error">{health.error.message}</Alert>}

      <div className="grid grid-2">
        {ITEMS.map((item, i) => (
          <ItemCard key={item.to} item={item} n={i + 1} health={health.data} />
        ))}
      </div>

      <Card title="Pipeline" subtitle="What happens to one photo, from upload to decision">
        <ol className="pipeline">
          {STEPS.map((s, i) => (
            <li key={s.title} className="pipe-step">
              <span className="pipe-idx">{i + 1}</span>
              <strong>{s.title}</strong>
              <span className="muted small">{s.text}</span>
            </li>
          ))}
        </ol>
      </Card>
    </div>
  )
}

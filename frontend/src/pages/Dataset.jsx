import { useCallback, useState } from 'react'
import { Link } from 'react-router-dom'
import { api, url } from '../api'
import { Alert, Badge, Card, Spinner } from '../components/ui'
import { useAsync } from '../hooks/useAsync'
import { photoLink, splitBadgeKind } from '../lib/dataset'
import { pad2 } from '../lib/format'

/** @typedef {import('../types').Photo} Photo */

/** Extra sentence after "Split: ..." for each photo split. */
const SPLIT_NOTE = {
  train: ' - this photo is in the recognizer gallery, so it will match itself (distance 0).',
  test: '',
  excluded: ' - exact duplicate of another photo, left out of the split.',
}

/**
 * Large view of one photo with its stored crop and links to the other pages.
 * @param {{ photo: Photo }} props
 */
function PhotoDetail({ photo }) {
  return (
    <div className="photo-detail">
      <img src={url(photo.image_url)} alt={`Photo ${photo.name}`} className="photo-large" />
      <div className="photo-side">
        <h4>{photo.name}</h4>
        {photo.face_url && (
          <div className="row gap">
            <img src={url(photo.face_url)} alt={`Stored face crop of ${photo.name}`} className="face-sm pixelated" />
            <span className="muted small">Stored 100{'×'}100 crop (faces_dataset.npz)</span>
          </div>
        )}
        <p className="muted small">
          Split: <strong>{photo.split}</strong>
          {SPLIT_NOTE[photo.split]}
        </p>
        <div className="row gap wrap">
          <Link className="btn" to={photoLink('/detect', photo.name)}>
            Detect face
          </Link>
          <Link className="btn" to={photoLink('/recognize', photo.name)}>
            Recognize
          </Link>
          <Link className="btn btn-ghost" to={photoLink('/eigenfaces', photo.name)}>
            Reconstruct
          </Link>
        </div>
      </div>
    </div>
  )
}

/**
 * Thumbnail grid of one person's photos.
 * @param {object} props
 * @param {import('../types').SubjectDetail} props.detail
 * @param {Photo | null} props.selected
 * @param {(photo: Photo) => void} props.onSelect
 */
function PhotoGrid({ detail, selected, onSelect }) {
  return (
    <div className="photo-grid">
      {detail.photos.map((p) => (
        <button
          key={p.index}
          type="button"
          className={`photo ${selected?.name === p.name ? 'selected' : ''}`}
          onClick={() => onSelect(p)}
          aria-pressed={selected?.name === p.name}
          title={p.name}
        >
          <img src={url(p.thumbnail_url)} alt={`Photo ${p.name}`} loading="lazy" />
          <span className="photo-cap">
            {pad2(p.index)}
            <Badge kind={splitBadgeKind(p.split)}>{p.split}</Badge>
          </span>
        </button>
      ))}
    </div>
  )
}

/**
 * Card with all photos of the selected person.
 * @param {{ subject: string, onClose: () => void }} props
 */
function SubjectCard({ subject, onClose }) {
  const loader = useCallback((signal) => api.subject(subject, signal), [subject])
  const detail = useAsync(loader)
  const [photo, setPhoto] = useState(null)
  const data = detail.loading ? null : detail.data
  const subtitle = data ? `${data.count} photos - ${data.n_train} used for training the eigenface model` : undefined

  return (
    <Card
      title={`Person ${subject}`}
      subtitle={subtitle}
      actions={
        <button type="button" className="btn btn-ghost" onClick={onClose}>
          Close
        </button>
      }
    >
      {detail.loading && <Spinner />}
      {detail.error && <Alert kind="error">{detail.error.message}</Alert>}
      {data && <PhotoGrid detail={data} selected={photo} onSelect={setPhoto} />}
      {photo && <PhotoDetail photo={photo} />}
    </Card>
  )
}

/**
 * Grid of all people, one cover thumbnail each.
 * @param {object} props
 * @param {import('../types').Subject[]} props.subjects
 * @param {string | null} props.selected
 * @param {(subject: string) => void} props.onSelect
 */
function SubjectGrid({ subjects, selected, onSelect }) {
  return (
    <div className="subject-grid">
      {subjects.map((s) => (
        <button
          key={s.subject}
          type="button"
          className={`subject ${selected === s.subject ? 'selected' : ''}`}
          onClick={() => onSelect(s.subject)}
          aria-pressed={selected === s.subject}
        >
          <img src={url(s.thumbnail_url)} alt={`Person ${s.subject}`} loading="lazy" />
          <span className="subject-cap">
            <strong>{s.subject}</strong>
            <span className="muted small">{s.count} photos</span>
          </span>
        </button>
      ))}
    </div>
  )
}

/** Browse the dataset: every person, then every photo of one person. */
export default function Dataset() {
  const subjects = useAsync(api.subjects)
  const [selected, setSelected] = useState(null)

  const select = (subject) => {
    setSelected(subject)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }
  const summary = subjects.data ? `${subjects.data.count} people, ${subjects.data.total_images} photos` : 'loading'

  return (
    <div className="page">
      <div className="page-head">
        <h1>Dataset</h1>
        <p className="muted">
          Georgia Tech face database - {summary}. Click a person to see all photos, then a photo to send it to detection or
          recognition.
        </p>
      </div>
      {subjects.loading && <Spinner />}
      {subjects.error && <Alert kind="error">{subjects.error.message}</Alert>}
      {/* key: a new person resets the selected photo */}
      {selected && <SubjectCard key={selected} subject={selected} onClose={() => setSelected(null)} />}
      {subjects.data && <SubjectGrid subjects={subjects.data.subjects} selected={selected} onSelect={select} />}
    </div>
  )
}

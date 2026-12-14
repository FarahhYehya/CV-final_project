import { Badge } from '../../components/ui'
import { barPercent } from '../../lib/recognition'

/** @typedef {import('../../types').Match} Match */

/**
 * One candidate person: crop, accept/reject badge and a distance bar with the threshold tick.
 * @param {{ match: Match, threshold: number | null, scale: number }} props
 */
function MatchRow({ match, threshold, scale }) {
  const accepted = threshold === null || match.distance <= threshold
  return (
    <div className={`match ${match.rank === 1 ? 'best' : ''}`}>
      <img src={match.thumbnail} alt={`Nearest training face of ${match.subject} (${match.match_name})`} className="pixelated" />
      <div className="match-body">
        <div className="row between">
          <strong>
            #{match.rank} {match.subject}
          </strong>
          {accepted ? <Badge kind="good">accept</Badge> : <Badge kind="bad">reject</Badge>}
        </div>
        <div className="muted small">photo {match.match_name}</div>
        <div className="dist-bar" title={`distance ${match.distance.toFixed(2)}`} aria-hidden>
          <span style={{ width: `${barPercent(match.distance, scale)}%` }} />
          {threshold !== null && <i style={{ left: `${barPercent(threshold, scale)}%` }} />}
        </div>
        <div className="small">d = {match.distance.toFixed(2)}</div>
      </div>
    </div>
  )
}

/**
 * Top-k people ranked by the distance of their nearest training face.
 * @param {{ matches: Match[], threshold: number | null, scale: number }} props
 */
export function MatchList({ matches, threshold, scale }) {
  return (
    <div className="matches">
      {matches.map((m) => (
        <MatchRow key={m.subject} match={m} threshold={threshold} scale={scale} />
      ))}
    </div>
  )
}

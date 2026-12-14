import { Card, ImageFrame, Kpi } from '../../components/ui'
import { pct } from '../../lib/format'

/**
 * KPI tiles, the mean face and the first eigenfaces of the PCA model.
 * @param {{ info: import('../../types').ModelInfo }} props
 */
export function ModelOverview({ info }) {
  const kFor = info.k_for_variance
  return (
    <>
      <div className="kpis kpis-4">
        <Kpi label="Eigenfaces used (k)" value={info.k} hint="chosen on validation splits" />
        <Kpi label="Variance at k" value={pct(info.variance_at_k)} />
        <Kpi label="Non-zero eigenfaces" value={info.n_components} hint={`from ${info.n_train} training faces`} />
        <Kpi label="k for 90 / 95 / 99%" value={`${kFor['0.9']} / ${kFor['0.95']} / ${kFor['0.99']}`} />
      </div>

      <div className="grid grid-eig">
        <Card title="Mean face μ">
          <ImageFrame src={info.mean_face} alt="Mean face" pixelated />
        </Card>
        <Card title={`First ${info.eigenfaces.length} eigenfaces`} subtitle="Percent = share of the total variance along that eigenface">
          <div className="eig-grid">
            {info.eigenfaces.map((e) => (
              <figure key={e.index} className="eig">
                <img src={e.image} alt={`Eigenface ${e.index}`} className="pixelated" />
                <figcaption>
                  #{e.index} <span className="muted">{pct(e.variance_ratio)}</span>
                </figcaption>
              </figure>
            ))}
          </div>
        </Card>
      </div>
    </>
  )
}

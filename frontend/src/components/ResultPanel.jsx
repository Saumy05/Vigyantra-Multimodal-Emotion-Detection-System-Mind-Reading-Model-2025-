import { MODALITY_NAMES, agreementText, confidenceWord, meta, percent, sortedProbs } from '../lib/emotions.js';

function Bars({ probs }) {
  return (
    <ul className="bars" aria-label="Emotion probabilities">
      {sortedProbs(probs).map(([label, p]) => (
        <li key={label}>
          <span className="bar-label">{meta(label).emoji} {meta(label).name}</span>
          <span className="bar-track">
            <span className="bar-fill" style={{ width: percent(p), background: meta(label).color }} />
          </span>
          <span className="bar-value">{percent(p)}</span>
        </li>
      ))}
    </ul>
  );
}

export default function ResultPanel({ result, error, loading }) {
  return (
    <section className="card result" aria-live="polite" aria-busy={loading}>
      <h2>Result</h2>
      {loading && <p className="muted">Analyzing…</p>}
      {error && <p className="error" role="alert">{error}</p>}
      {!result && !loading && !error && (
        <p className="muted">Capture a face, record your voice and/or type something, then press “Analyze”.</p>
      )}
      {result && (
        <>
          <div className="headline">
            <span className="big-emoji" aria-hidden="true">{meta(result.fusion.dominant).emoji}</span>
            <div>
              <div className="dominant">{meta(result.fusion.dominant).name}</div>
              <div className="muted">
                {percent(result.fusion.confidence)} · {confidenceWord(result.fusion.confidence)} confidence
              </div>
            </div>
          </div>
          <p className="agreement">{agreementText(result.fusion.agreement, result.fusion.modalities_used)}</p>
          <Bars probs={result.fusion.probs} />

          <h3>By signal</h3>
          <div className="modalities">
            {result.modalities.map((m) => (
              <div className="modality" key={m.modality}>
                <strong>{MODALITY_NAMES[m.modality] ?? m.modality}</strong>
                <span>{meta(m.label).emoji} {meta(m.label).name}</span>
                <span className="muted">
                  confidence {percent(m.confidence)}
                  {result.fusion.contributions[m.modality] != null &&
                    ` · weight ${percent(result.fusion.contributions[m.modality])}`}
                </span>
                {m.modality === 'text' && m.details?.matched?.length > 0 && (
                  <span className="muted">
                    Cues: {m.details.matched.map((c) => c.word).join(', ')}
                  </span>
                )}
                {m.modality === 'audio' && <span className="muted">Heuristic, not a trained model</span>}
              </div>
            ))}
          </div>
          {result.warnings?.map((w) => <p className="warning" key={w}>{w}</p>)}
        </>
      )}
      <p className="disclaimer">
        Emotion estimates are probabilistic guesses from expression, tone and wording. They can be wrong, vary by
        person and culture, and do not reveal what someone actually feels. Don’t use them for decisions about people.
      </p>
    </section>
  );
}

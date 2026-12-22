import { useEffect, useState } from 'react';
import AudioPanel from './components/AudioPanel.jsx';
import ResultPanel from './components/ResultPanel.jsx';
import TextPanel from './components/TextPanel.jsx';
import WebcamPanel from './components/WebcamPanel.jsx';
import { analyzeAll, getHealth } from './lib/api.js';

export default function App() {
  const [image, setImage] = useState(null);
  const [imageUrl, setImageUrl] = useState('');
  const [audio, setAudio] = useState(null);
  const [text, setText] = useState('');
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [health, setHealth] = useState(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: 'down' }));
  }, []);

  useEffect(() => {
    if (!image) { setImageUrl(''); return undefined; }
    const url = URL.createObjectURL(image);
    setImageUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [image]);

  const hasInput = Boolean(image || audio || text.trim());

  async function analyze() {
    setLoading(true);
    setError('');
    try {
      setResult(await analyzeAll({ image, audio, text }));
    } catch (e) {
      setResult(null);
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }

  function reset() {
    setImage(null); setAudio(null); setText(''); setResult(null); setError('');
  }

  return (
    <main>
      <header>
        <h1>Vigyantra</h1>
        <p className="tagline">Multimodal emotion detection from face, voice and text</p>
        {health?.status === 'down' && (
          <p className="error" role="alert">Backend not reachable. Start it with <code>uvicorn app.main:app --port 8000</code>.</p>
        )}
        {health?.status === 'ok' && !health.face_models_loaded && (
          <p className="warning">Face models are missing. Run <code>python scripts/download_models.py</code> in <code>backend/</code>.</p>
        )}
      </header>

      <div className="grid">
        <div className="col">
          <WebcamPanel onFrame={setImage} />
          {imageUrl && (
            <div className="card">
              <strong>Frame to analyze</strong>
              <img src={imageUrl} alt="Captured frame" className="thumb" />
              <button className="ghost" onClick={() => setImage(null)}>Remove</button>
            </div>
          )}
          <AudioPanel audio={audio} onAudio={setAudio} />
          <TextPanel text={text} onChange={setText} />
          <div className="row">
            <button className="primary" disabled={!hasInput || loading} onClick={analyze}>
              {loading ? 'Analyzing…' : 'Analyze'}
            </button>
            <button className="ghost" onClick={reset}>Reset</button>
          </div>
        </div>
        <div className="col">
          <ResultPanel result={result} error={error} loading={loading} />
        </div>
      </div>
    </main>
  );
}

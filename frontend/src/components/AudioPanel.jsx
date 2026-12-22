import { useEffect, useRef, useState } from 'react';
import { blobToWav16k } from '../lib/wav.js';

const MAX_SECONDS = 15;

export default function AudioPanel({ audio, onAudio }) {
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState('');
  const [url, setUrl] = useState('');
  const recorder = useRef(null);
  const stream = useRef(null);
  const timer = useRef(null);
  const chunks = useRef([]);
  const elapsed = useRef(0);

  useEffect(() => () => { clearInterval(timer.current); stream.current?.getTracks().forEach((t) => t.stop()); }, []);
  useEffect(() => { if (!audio) setUrl(''); }, [audio]);

  async function start() {
    setError('');
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      setError('Microphone access was denied or is unavailable.');
      return;
    }
    chunks.current = [];
    const rec = new MediaRecorder(stream.current);
    rec.ondataavailable = (e) => e.data.size && chunks.current.push(e.data);
    rec.onstop = async () => {
      stream.current.getTracks().forEach((t) => t.stop());
      try {
        const wav = await blobToWav16k(new Blob(chunks.current, { type: rec.mimeType }));
        onAudio(wav);
        setUrl(URL.createObjectURL(wav));
      } catch {
        setError('Could not process the recording. Try again.');
      }
    };
    recorder.current = rec;
    rec.start();
    setRecording(true);
    elapsed.current = 0;
    setSeconds(0);
    timer.current = setInterval(() => {
      elapsed.current += 1;
      setSeconds(elapsed.current);
      if (elapsed.current >= MAX_SECONDS) stop();
    }, 1000);
  }

  function stop() {
    clearInterval(timer.current);
    if (recorder.current?.state === 'recording') recorder.current.stop();
    setRecording(false);
  }

  return (
    <section className="card">
      <h2>Voice</h2>
      <p className="muted">Speak naturally for a few seconds (max {MAX_SECONDS}s).</p>
      <div className="row">
        {!recording ? (
          <button onClick={start}>🎙 Record</button>
        ) : (
          <button className="danger" onClick={stop}>⏹ Stop ({seconds}s)</button>
        )}
        {audio && !recording && <button className="ghost" onClick={() => onAudio(null)}>Clear</button>}
      </div>
      {url && <audio controls src={url} aria-label="Your recording" />}
      {error && <p className="error" role="alert">{error}</p>}
    </section>
  );
}

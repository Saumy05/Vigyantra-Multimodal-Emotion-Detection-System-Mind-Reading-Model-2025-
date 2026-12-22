import { useCallback, useEffect, useRef, useState } from 'react';
import { analyzeFace } from '../lib/api.js';
import { meta, percent } from '../lib/emotions.js';

const LIVE_INTERVAL_MS = 2000;

export default function WebcamPanel({ onFrame }) {
  const video = useRef(null);
  const canvas = useRef(null);
  const [on, setOn] = useState(false);
  const [live, setLive] = useState(false);
  const [faces, setFaces] = useState([]);
  const [error, setError] = useState('');
  const busy = useRef(false); // a ref, so the interval never reads a stale value
  const stream = useRef(null);

  const stopCamera = useCallback(() => {
    stream.current?.getTracks().forEach((t) => t.stop());
    stream.current = null;
    setOn(false);
    setLive(false);
    setFaces([]);
  }, []);
  useEffect(() => stopCamera, [stopCamera]);

  async function startCamera() {
    setError('');
    try {
      stream.current = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
      video.current.srcObject = stream.current;
      await video.current.play();
      setOn(true);
    } catch {
      setError('Camera access was denied or is unavailable.');
    }
  }

  /** Grab the current frame as a JPEG. The frame is *not* mirrored, so box coordinates line up. */
  const grab = useCallback(
    () =>
      new Promise((resolve) => {
        const v = video.current;
        if (!v || !v.videoWidth) return resolve(null);
        const c = canvas.current;
        c.width = v.videoWidth;
        c.height = v.videoHeight;
        c.getContext('2d').drawImage(v, 0, 0);
        c.toBlob(resolve, 'image/jpeg', 0.85);
      }),
    [],
  );

  async function capture() {
    const blob = await grab();
    if (blob) onFrame(blob);
  }

  // Live mode: analyze the face every couple of seconds (face only, no fusion).
  useEffect(() => {
    if (!live || !on) return undefined;
    let cancelled = false;
    const tick = async () => {
      if (busy.current) return;
      const blob = await grab();
      if (!blob || cancelled) return;
      busy.current = true;
      try {
        const res = await analyzeFace(blob);
        if (!cancelled) { setFaces(res.faces); setError(''); }
      } catch (e) {
        if (!cancelled) { setError(e.message); setLive(false); }
      } finally {
        busy.current = false;
      }
    };
    tick();
    const id = setInterval(tick, LIVE_INTERVAL_MS);
    return () => { cancelled = true; clearInterval(id); };
  }, [live, on, grab]);

  return (
    <section className="card">
      <h2>Face</h2>
      <div className="video-wrap">
        <video ref={video} playsInline muted className="mirror" aria-label="Webcam preview" />
        {faces.map((f, i) => (
          <div
            key={i}
            className="face-box"
            style={{
              // The preview is mirrored, so flip the x coordinate.
              left: `${(1 - (f.box.x + f.box.w)) * 100}%`,
              top: `${f.box.y * 100}%`,
              width: `${f.box.w * 100}%`,
              height: `${f.box.h * 100}%`,
              borderColor: meta(f.label).color,
            }}
          >
            <span style={{ background: meta(f.label).color }}>
              {meta(f.label).emoji} {meta(f.label).name} {percent(f.probs[f.label])}
            </span>
          </div>
        ))}
        {!on && <div className="video-placeholder">Camera is off</div>}
      </div>
      <canvas ref={canvas} hidden />
      <div className="row">
        {!on ? (
          <button onClick={startCamera}>📷 Start camera</button>
        ) : (
          <>
            <button onClick={capture}>Use this frame</button>
            <button className={live ? 'danger' : 'ghost'} onClick={() => setLive((l) => !l)}>
              {live ? 'Stop live' : 'Live preview'}
            </button>
            <button className="ghost" onClick={stopCamera}>Turn off</button>
          </>
        )}
      </div>
      <p className="muted">Frames are sent to your own backend, analyzed in memory and never saved.</p>
      {error && <p className="error" role="alert">{error}</p>}
    </section>
  );
}

// Thin client for the FastAPI backend. In dev, Vite proxies /api to localhost:8000;
// in production set VITE_API_URL to the backend's origin.
const BASE = import.meta.env?.VITE_API_URL ?? '';

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new ApiError('Cannot reach the backend. Is it running on port 8000?', 0);
  }
  if (!res.ok) {
    let message = res.statusText;
    try {
      const body = await res.json();
      message = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch { /* keep statusText */ }
    throw new ApiError(message, res.status);
  }
  return res.json();
}

export const getHealth = () => request('/api/health');

export function analyzeFace(imageBlob) {
  const form = new FormData();
  form.append('file', imageBlob, 'frame.jpg');
  return request('/api/analyze/face', { method: 'POST', body: form });
}

/** Build the multipart body for a fused request; only provided inputs are included. */
export function buildAnalyzeForm({ image, audio, text }) {
  const form = new FormData();
  if (image) form.append('image', image, 'frame.jpg');
  if (audio) form.append('audio', audio, 'voice.wav');
  if (text && text.trim()) form.append('text', text);
  return form;
}

export function analyzeAll(inputs) {
  return request('/api/analyze', { method: 'POST', body: buildAnalyzeForm(inputs) });
}

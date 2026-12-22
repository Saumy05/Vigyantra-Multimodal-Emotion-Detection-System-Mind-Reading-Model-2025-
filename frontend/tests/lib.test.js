import { describe, expect, it, vi, afterEach } from 'vitest';
import { agreementText, confidenceWord, EMOTIONS, meta, percent, sortedProbs } from '../src/lib/emotions.js';
import { encodeWav } from '../src/lib/wav.js';
import { ApiError, analyzeAll, buildAnalyzeForm, getHealth } from '../src/lib/api.js';

describe('emotions helpers', () => {
  it('covers exactly the backend label set', () => {
    expect(Object.keys(EMOTIONS).sort()).toEqual(['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']);
  });
  it('formats and sorts probabilities', () => {
    expect(percent(0.456)).toBe('46%');
    expect(percent(undefined)).toBe('0%');
    expect(sortedProbs({ a: 0.1, b: 0.7, c: 0.2 }).map(([k]) => k)).toEqual(['b', 'c', 'a']);
  });
  it('has a safe fallback for unknown labels', () => {
    expect(meta('mystery').name).toBe('mystery');
  });
  it('describes confidence and agreement', () => {
    expect(confidenceWord(0.9)).toBe('high');
    expect(confidenceWord(0.6)).toBe('moderate');
    expect(confidenceWord(0.2)).toBe('low');
    expect(agreementText(1, ['face', 'text'])).toMatch(/agree/);
    expect(agreementText(0.5, ['face', 'text'])).toMatch(/partly/);
    expect(agreementText(0.33, ['a', 'b', 'c'])).toMatch(/caution/);
    expect(agreementText(null, ['text'])).toMatch(/one signal/);
  });
});

describe('encodeWav', () => {
  const samples = new Float32Array([0, 0.5, -0.5, 1, -1, 2]); // 2 is out of range and must clip
  const wav = encodeWav(samples, 16000);
  const view = new DataView(wav.buffer);
  const str = (o, n) => String.fromCharCode(...wav.slice(o, o + n));

  it('writes a valid 16-bit mono PCM header', () => {
    expect(str(0, 4)).toBe('RIFF');
    expect(str(8, 4)).toBe('WAVE');
    expect(str(12, 4)).toBe('fmt ');
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(16000);
    expect(view.getUint16(34, true)).toBe(16);
    expect(str(36, 4)).toBe('data');
    expect(view.getUint32(40, true)).toBe(samples.length * 2);
    expect(wav.length).toBe(44 + samples.length * 2);
    expect(view.getUint32(4, true)).toBe(wav.length - 8);
  });
  it('encodes and clips sample values', () => {
    const v = (i) => view.getInt16(44 + i * 2, true);
    expect(v(0)).toBe(0);
    expect(v(1)).toBe(16383); // 0.5 * 32767, truncated
    expect(v(2)).toBe(-16384);
    expect(v(3)).toBe(32767);
    expect(v(4)).toBe(-32768);
    expect(v(5)).toBe(32767);
  });
});

describe('api client', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('builds a multipart body from only the provided inputs', () => {
    const form = buildAnalyzeForm({ image: new Blob(['x']), audio: null, text: '  hi  ' });
    expect([...form.keys()].sort()).toEqual(['image', 'text']);
    expect([...buildAnalyzeForm({ text: '   ' }).keys()]).toEqual([]);
  });
  it('returns parsed JSON on success', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: true, json: async () => ({ status: 'ok' }) }));
    expect(await getHealth()).toEqual({ status: 'ok' });
  });
  it('surfaces the backend error detail', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false, status: 503, statusText: 'Service Unavailable', json: async () => ({ detail: 'Face models not found.' }),
    }));
    await expect(analyzeAll({ text: 'x' })).rejects.toMatchObject({ message: 'Face models not found.', status: 503 });
  });
  it('gives a friendly message when the backend is unreachable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('failed')));
    const err = await getHealth().catch((e) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err.message).toMatch(/Cannot reach the backend/);
  });
});

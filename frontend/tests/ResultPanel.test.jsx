import { describe, expect, it } from 'vitest';
import { renderToString } from 'react-dom/server';
import ResultPanel from '../src/components/ResultPanel.jsx';

// React's server renderer separates adjacent text nodes with <!-- --> markers.
const render = (el) => renderToString(el).replaceAll('<!-- -->', '');

const result = {
  fusion: {
    dominant: 'sad', confidence: 0.62, agreement: 0.5, modalities_used: ['face', 'text'],
    probs: { angry: 0.05, disgust: 0.02, fear: 0.06, happy: 0.1, neutral: 0.15, sad: 0.62, surprise: 0 },
    contributions: { face: 0.6, text: 0.4 },
  },
  modalities: [
    { modality: 'face', label: 'sad', confidence: 0.8, probs: {}, details: {} },
    { modality: 'text', label: 'happy', confidence: 0.4, probs: {}, details: { matched: [{ word: 'great' }, { word: 'fine' }] } },
  ],
  warnings: ['No face was detected in the image.'],
};

describe('ResultPanel', () => {
  it('shows the empty state', () => {
    expect(render(<ResultPanel result={null} />)).toMatch(/press “Analyze”/);
  });
  it('shows the headline, agreement, per-signal readings, cues and warnings', () => {
    const html = render(<ResultPanel result={result} />);
    expect(html).toMatch(/Sad/);
    expect(html).toMatch(/62%/);
    expect(html).toMatch(/moderate confidence/);
    expect(html).toMatch(/partly disagree/);
    expect(html).toMatch(/Face/);
    expect(html).toMatch(/Cues: great, fine/);
    expect(html).toMatch(/No face was detected/);
  });
  it('always shows the responsible-use disclaimer', () => {
    expect(render(<ResultPanel result={null} />)).toMatch(/can be wrong/);
  });
  it('renders errors with an alert role and escapes content', () => {
    const html = render(<ResultPanel result={null} error={'<img src=x onerror=alert(1)>'} />);
    expect(html).toMatch(/role="alert"/);
    expect(html).not.toMatch(/<img src=x/);
  });
});

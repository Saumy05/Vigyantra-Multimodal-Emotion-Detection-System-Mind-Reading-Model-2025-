// Display metadata for the shared label set (must match backend/app/emotions.py LABELS).
export const EMOTIONS = {
  angry: { emoji: '😠', color: '#dc2626', name: 'Angry' },
  disgust: { emoji: '🤢', color: '#65a30d', name: 'Disgust' },
  fear: { emoji: '😨', color: '#7c3aed', name: 'Fear' },
  happy: { emoji: '😊', color: '#f59e0b', name: 'Happy' },
  neutral: { emoji: '😐', color: '#6b7280', name: 'Neutral' },
  sad: { emoji: '😢', color: '#2563eb', name: 'Sad' },
  surprise: { emoji: '😮', color: '#ec4899', name: 'Surprise' },
};

export const MODALITY_NAMES = { face: 'Face', audio: 'Voice', text: 'Text' };

export const percent = (p) => `${Math.round((p ?? 0) * 100)}%`;

/** [[label, prob], ...] sorted from most to least likely. */
export const sortedProbs = (probs = {}) => Object.entries(probs).sort((a, b) => b[1] - a[1]);

export const meta = (label) => EMOTIONS[label] ?? { emoji: '❔', color: '#6b7280', name: label };

/** Plain-language confidence band for the headline number. */
export function confidenceWord(c) {
  if (c >= 0.75) return 'high';
  if (c >= 0.5) return 'moderate';
  return 'low';
}

/** Describe how much the modalities agreed (null when only one was used). */
export function agreementText(agreement, used = []) {
  if (agreement == null) return used.length === 1 ? 'Only one signal was used.' : '';
  if (agreement === 1) return 'All signals agree.';
  if (agreement >= 0.5) return 'The signals partly disagree.';
  return 'The signals disagree, so treat this result with caution.';
}

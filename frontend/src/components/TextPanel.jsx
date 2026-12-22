export default function TextPanel({ text, onChange }) {
  return (
    <section className="card">
      <h2>Text</h2>
      <label htmlFor="text-input" className="muted">How are you feeling? Write a sentence or two.</label>
      <textarea
        id="text-input"
        value={text}
        maxLength={5000}
        rows={4}
        placeholder="e.g. I'm so excited about tomorrow!"
        onChange={(e) => onChange(e.target.value)}
      />
    </section>
  );
}

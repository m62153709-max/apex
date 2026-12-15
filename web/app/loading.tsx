export default function Loading() {
  return (
    <div className="loading" role="status" aria-live="polite">
      <div className="bar" /><div className="bar short" /><div className="bar" />
      <p className="muted">Reading research outputs…</p>
    </div>
  );
}

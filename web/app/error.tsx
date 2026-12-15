"use client";
export default function ErrorView({ error, reset }: { error: Error; reset: () => void }) {
  return (
    <div className="notice bad" role="alert">
      <p><b>This view could not be rendered.</b> A research file may have an unexpected shape. {error.message}</p>
      <button className="plain" type="button" onClick={reset}>Retry</button>
    </div>
  );
}

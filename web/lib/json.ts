/** Python's json.dumps emits NaN/Infinity, which JSON.parse rejects. Map them (outside strings) to null. */
export function parseJson(text: string): unknown {
  return JSON.parse(text.replace(/("(?:\\.|[^"\\])*")|-?Infinity|NaN/g, (_m, str) => str ?? "null"));
}

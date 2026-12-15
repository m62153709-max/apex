import Link from "next/link";
import { notFound } from "next/navigation";
import { ARCHIVE, documents, json, jsonl, mtime, text, type Problem } from "@/lib/data";
import { DASH, show, when } from "@/lib/format";
import { Header, JsonView, Md, Problems, Section } from "@/components/ui";

const isPapers = (v: unknown): v is Record<string, any>[] => Array.isArray(v) && v.length > 0 && v.every((p) => p && typeof p.title === "string" && !("status" in p));

function Papers({ items }: { items: Record<string, any>[] }) {
  const sorted = [...items].sort((a, b) => (a.rank ?? Infinity) - (b.rank ?? Infinity));
  return (
    <Section title="Papers" aside={`${items.length} · in the lab's rank order where given`}>
      {sorted.map((p, i) => (
        <details key={p.id ?? i}>
          <summary>
            <span className="mono muted">{p.rank ?? DASH}</span> &nbsp; {p.title}
            <span className="muted"> — {[show(p.authors), p.year, p.sport, p.verification && `verified: ${p.verification}`].filter((x) => x && x !== DASH).join(" · ")}</span>
          </summary>
          <div><JsonView value={p} /></div>
        </details>
      ))}
    </Section>
  );
}

export default async function Document({ params }: { params: Promise<{ slug: string[] }> }) {
  const [key, ...rest] = (await params).slug.map(decodeURIComponent);
  const a = ARCHIVE.find((x) => x.key === key);
  const name = rest.join("/");
  // Only files that the directory listing returns are readable, so the URL cannot traverse elsewhere.
  if (!a || !documents(a.dir).includes(name)) notFound();
  const rel = `${a.dir}/${name}`;
  const problems: Problem[] = [];
  const body = name.endsWith(".json") ? json(rel, problems) : name.endsWith(".jsonl") ? jsonl(rel, problems) : null;
  return (
    <>
      <Header title={name} note={<><Link href="/archive">Research Archive</Link> · {a.title} · <code>{rel}</code> · modified {when(mtime(rel))}</>} />
      <Problems items={problems} />
      {name.endsWith(".md") ? <Md source={text(rel) ?? ""} />
        : isPapers(body) ? <Papers items={body} />
        : body !== null ? <JsonView value={body} />
        : <pre className="md" style={{ whiteSpace: "pre-wrap" }}>{text(rel)}</pre>}
    </>
  );
}

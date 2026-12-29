import { useEffect, useMemo, useRef, useState } from "react";
import { api, type Finding } from "../api";
import { onFrame } from "../loop";
import { get, use } from "../store";
import { audition, source, tell } from "../studio";
import { beatIndex } from "../time";
import { checkName, number, trackName } from "../words";
import { Icon } from "./Icon";

export const BUDGETS = [1000, 2000, 4000, 8000, 16000, 50000];

interface Line { text: string; bar: number | null; kind: "head" | "speech" | "bar" | "" }

/** Which bar each line is about, so that the text can follow the playhead. */
function lines(text: string): Line[] {
  let bar: number | null = null, speech = false;
  return text.split("\n").map((t) => {
    const m = /^BAR (\d+)/.exec(t);
    if (m) bar = Number(m[1]);
    else if (!/^\s{6,}\S/.test(t)) bar = null;
    if (t.startsWith("<untrusted_speech")) speech = true;
    const kind = speech ? "speech" : t.startsWith("#") ? "head" : bar !== null ? "bar" : "";
    if (t.startsWith("</untrusted_speech")) speech = false;
    return { text: t, bar, kind };
  });
}

function Meter({ label, value, title }: { label: string; value: number | null | undefined; title: string }) {
  const part = value == null ? 0 : Math.max(0, Math.min(100, value));
  return (
    <div className="meter" title={title}>
      <span id={`m-${label}`}>{label}</span>
      <strong>{value == null ? "–" : `${value.toFixed(value > 99.9 || value < 10 ? 2 : 1)}%`}</strong>
      <div role="meter" aria-labelledby={`m-${label}`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(part * 100) / 100}><i style={{ transform: `scaleX(${part / 100})` }} /></div>
    </div>
  );
}

function Audit() {
  const audit = use((s) => s.frame?.residual_audit);
  return (
    <div className="audit">
      <Meter label="Captured energy" value={audit?.named_tracks_pct} title="How much of the recording's energy is in the named tracks. The rest is in the residual, and nothing is thrown away." />
      <Meter label="Explained by events" value={audit?.event_coverage_pct} title="How much of the sound belongs to a note, a hit, a word or a named sound" />
      <p className="books">
        {!audit ? "The books are closed when the recording is finished." : audit.null_test.passed
          ? `The tracks add up to the recording. Largest error ${audit.null_test.peak_error.toExponential(1)}, residual ${audit.residual_pct.toFixed(2)}%.`
          : "The tracks do not add up to the recording."}
      </p>
    </div>
  );
}

function Findings({ list }: { list: Finding[] }) {
  if (!list.length) return null;
  const end = source.duration();
  return (
    <ul className="findings" aria-label="Mix faults">
      {list.map((f) => (
        <li key={f.id}>
          <button onClick={() => audition({ start: f.start_sec ?? 0, end: f.end_sec ?? end, tracks: f.tracks, id: f.id, name: checkName(f.check) })}>
            <Icon name="warn" />
            <span className="what">{checkName(f.check)}<small>{f.severity}</small></span>
            <span className="where">{f.bar_start === null ? "Whole song" : f.bar_end && f.bar_end !== f.bar_start ? `Bars ${f.bar_start}–${f.bar_end}` : `Bar ${f.bar_start}`}</span>
            <span className="why">{f.summary}. {f.suggestion}</span>
            <span className="hidden">Loops {f.tracks.map(trackName).join(" and ")}</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

export function AgentView() {
  const projectId = use((s) => s.projectId), frame = use((s) => s.frame), report = use((s) => s.report), recording = use((s) => s.recording);
  const [mode, setMode] = useState<"text" | "json">("text"), [budget, setBudget] = useState(4000);
  const [seen, setSeen] = useState<{ text: string; tokens: number } | null>(null);
  const pre = useRef<HTMLPreElement>(null);

  useEffect(() => {
    if (!projectId || !frame?.meta.revision_id) return;
    const stop = new AbortController();
    // during a recording the project changes every second or two; one picture at a time is enough
    const wait = setTimeout(() => {
      (mode === "text" ? api.packet(projectId, budget, stop.signal) : api.overview(projectId, stop.signal))
        .then((p) => setSeen({ text: p.text, tokens: p.estimated_tokens }))
        .catch((e: unknown) => !stop.signal.aborted && !recording && tell(String(e instanceof Error ? e.message : e), "problem"));
    }, recording ? 300 : 0);
    return () => {
      clearTimeout(wait);
      stop.abort();
    };
  }, [projectId, frame, report, mode, budget, recording]);

  const parts = useMemo(() => (seen ? lines(seen.text) : []), [seen]);

  // the bar that is heard is lit in the text
  useEffect(() => {
    let lit: number | null = null;
    return onFrame(() => {
      const f = get().frame, box = pre.current;
      if (!f || !box) return;
      const beat = f.beats[beatIndex(f.beats, Math.round(source.position() * f.meta.sample_rate))], bar = beat?.[1] ?? null;
      if (bar === lit) return;
      box.querySelectorAll("[data-lit]").forEach((l) => l.removeAttribute("data-lit"));
      const now = box.querySelectorAll<HTMLElement>(`[data-bar="${bar}"]`);
      now.forEach((l) => l.setAttribute("data-lit", ""));
      if (now[0] && get().playing) box.scrollTop = now[0].offsetTop - box.clientHeight * 0.4;
      lit = bar;
    });
  }, [parts]);

  return (
    <aside className="agent" aria-label="What the agent sees">
      <header>
        <h2>What the agent sees</h2>
        <div className="choice" role="radiogroup" aria-label="Format">
          {(["text", "json"] as const).map((m) => <button key={m} role="radio" aria-checked={mode === m} onClick={() => setMode(m)}>{m === "text" ? "ASCII" : "JSON"}</button>)}
        </div>
      </header>
      <Audit />
      <Findings list={report?.findings ?? []} />
      <div className="budget">
        <p><strong>{seen ? number(seen.tokens) : "–"}</strong> tokens<small title="Claude's own tokenizer is not public. This count is on the high side, so the text never costs more than it says.">estimate, on the high side</small></p>
        {mode === "text" && (
          <label>of <select value={budget} onChange={(e) => setBudget(Number(e.target.value))} aria-label="Token budget">{BUDGETS.map((b) => <option key={b} value={b}>{number(b)}</option>)}</select></label>
        )}
        <button aria-label="Copy" title="Copy" disabled={!seen} onClick={() => navigator.clipboard.writeText(seen!.text).then(() => tell("Copied. Paste it into any chat."), () => tell("The browser did not allow copying.", "problem"))}><Icon name="copy" /></button>
      </div>
      <pre ref={pre} tabIndex={0} aria-label="The text an agent gets">
        {parts.map((l, i) => <span key={i} data-kind={l.kind || undefined} data-bar={l.bar ?? undefined}>{l.text}{"\n"}</span>)}
      </pre>
    </aside>
  );
}

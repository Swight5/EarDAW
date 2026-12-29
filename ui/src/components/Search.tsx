import { useEffect, useRef, useState, type KeyboardEvent } from "react";
import { api, type Found, type Hit } from "../api";
import { set, use } from "../store";
import { auditionHit, placeOf, show, stage } from "../studio";
import { timecode } from "../time";
import { trackName } from "../words";
import { Dialog } from "./Dialog";
import { Icon } from "./Icon";

const IDEAS = ["snare hits in bar 12", "where they say hello", "kick bass masking", "unclassified", "chords Em", "bass notes below E2", "chorus"];
const KINDS: Record<string, string> = { finding: "Whole mix", section: "Part", place: "Place" };

export function Search() {
  const projectId = use((s) => s.projectId);
  const [text, setText] = useState(""), [found, setFound] = useState<Found | null>(null), [problem, setProblem] = useState(""), [at, setAt] = useState(0);
  const list = useRef<HTMLUListElement>(null);
  const hits = found?.hits ?? [];

  useEffect(() => {
    if (!projectId || !text.trim()) return;
    const stop = new AbortController();
    const wait = setTimeout(() => {
      api.search(projectId, text, stop.signal).then((f) => {
        setFound(f);
        setProblem("");
        setAt(0);
        set({ marks: f.hits });
      }).catch((e: unknown) => !stop.signal.aborted && setProblem(e instanceof Error ? e.message : String(e)));
    }, 70);
    return () => {
      clearTimeout(wait);
      stop.abort();
    };
  }, [projectId, text]);

  const change = (t: string) => {
    setText(t);
    if (!t.trim()) {
      setFound(null);
      set({ marks: [] });
    }
  };
  const go = (n: number) => {
    const to = Math.max(0, Math.min(hits.length - 1, n)), h = hits[to];
    if (!h) return;
    setAt(to);
    stage.reveal(h.start_sec, h.end_sec);
    set({ selected: h.event_id ?? h.finding_id });
    list.current?.children[to]?.scrollIntoView({ block: "nearest" });
  };
  const take = (h: Hit | undefined) => {
    if (!h) return;
    show(null);
    auditionHit(h);
  };
  const key = (e: KeyboardEvent) => {
    const does: Record<string, () => void> = { ArrowDown: () => go(at + 1), ArrowUp: () => go(at - 1), PageDown: () => go(at + 8), PageUp: () => go(at - 8), Enter: () => take(hits[at]) };
    if (!does[e.key]) return;
    e.preventDefault();
    does[e.key]!();
  };

  return (
    <Dialog title="Search the sound" className="search" bare>
      <div className="field">
        <Icon name="search" />
        <input
          autoFocus value={text} onChange={(e) => change(e.target.value)} onKeyDown={key} placeholder="snare hits in bar 12" spellCheck={false} autoComplete="off"
          role="combobox" aria-label="Search the sound" aria-expanded={hits.length > 0} aria-controls="hits" aria-activedescendant={hits.length ? `hit-${at}` : undefined}
        />
        <kbd>Esc</kbd>
      </div>
      {!text.trim() ? (
        <div className="ideas"><p>Ask for a sound, a word, a chord, a bar or a fault. Nothing leaves this computer.</p>{IDEAS.map((i) => <button key={i} onClick={() => change(i)}>{i}</button>)}</div>
      ) : (
        <>
          <p className="understood" role="status">{problem || (found && `${found.total} ${found.total === 1 ? "match" : "matches"} for ${found.understood}`)}</p>
          <ul id="hits" role="listbox" aria-label="Matches" ref={list}>
            {hits.map((h, i) => (
              <li key={i} id={`hit-${i}`} role="option" aria-selected={i === at} data-role={h.track ?? undefined} onPointerMove={() => i !== at && setAt(i)} onClick={() => take(h)}>
                <span className="swatch" aria-hidden="true" />
                <span className="what">{h.title.replace(/^[a-z]/, (l) => l.toUpperCase())}{h.detail && <small>{h.detail}</small>}</span>
                <span className="kind">{h.tracks.length ? h.tracks.map(trackName).join(" and ") : KINDS[h.kind] ?? h.kind}</span>
                <span className="where">{placeOf(h.start_sec)}</span>
                <span className="when">{timecode(h.start_sec)}</span>
              </li>
            ))}
          </ul>
          {hits.length > 0 && <footer><span><kbd>↑</kbd> <kbd>↓</kbd> show it</span><span><kbd>Enter</kbd> loop it alone</span></footer>}
        </>
      )}
    </Dialog>
  );
}

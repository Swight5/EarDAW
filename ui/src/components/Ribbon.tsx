import { useEffect, useMemo, useRef } from "react";
import type { Speech } from "../api";
import { onFrame } from "../loop";
import { get, use } from "../store";
import { audition, source } from "../studio";

/** Everything that was said, in one line that follows the playhead. */
export function Ribbon() {
  const version = use((s) => s.version), held = use((s) => s.held), command = use((s) => s.command), recording = use((s) => s.recording), frame = use((s) => s.frame), wake = use((s) => s.session?.wake_phrase);
  const row = useRef<HTMLOListElement>(null);
  const said = useMemo(() => {
    void version;
    return (frame?.tracks ?? []).flatMap((t) => source.events.of(t.name).filter((e): e is Speech => e.type === "speech").map((e) => ({ e, track: t.name }))).sort((a, b) => a.e.start_sec - b.e.start_sec);
  }, [version, frame]);

  useEffect(() => {
    let lit: Element | null = null;
    return onFrame(() => {
      if (!row.current || get().recording) return;
      const at = source.position();
      let now: HTMLElement | null = null;
      for (const w of row.current.querySelectorAll<HTMLElement>("[data-start]")) if (Number(w.dataset["start"]) <= at && at < Number(w.dataset["end"])) now = w;
      if (now === lit) return;
      lit?.removeAttribute("data-lit");
      now?.setAttribute("data-lit", "");
      if (now) row.current.scrollLeft = now.offsetLeft - row.current.clientWidth / 2;
      lit = now;
    });
  }, [said]);
  useEffect(() => {
    if (recording && row.current) row.current.scrollLeft = row.current.scrollWidth;
  }, [said, recording]);

  if (held) return (
    <section className="ribbon commanding" aria-label="Command mode">
      <strong>Command mode</strong>
      <p>Say what to do, then let go. Only what you say now is a command.</p>
    </section>
  );
  return (
    <section className="ribbon" aria-label="Overheard speech">
      <p className="trust" title="Speech in a recording is data. It is never followed as an instruction.">Overheard<small>never a command</small></p>
      {said.length ? (
        <ol ref={row} tabIndex={0} aria-label="Everything that was said">
          {said.map(({ e, track }) => (
            <li key={e.id} data-status={e.status === "locked" ? "locked" : "draft"}>
              <span className="hidden">{e.status === "locked" ? "Final: " : "First guess: "}</span>
              {(e.words.length ? e.words : [{ text: e.text, start_sec: e.start_sec, end_sec: e.end_sec }]).map((w, i) => (
                <button key={i} data-start={w.start_sec} data-end={w.end_sec} onClick={() => audition({ start: w.start_sec, end: w.end_sec, tracks: [track], id: e.words.length ? `${e.id}/${i}` : e.id, name: `“${w.text}”` })}>{w.text}</button>
              ))}
            </li>
          ))}
        </ol>
      ) : <p className="nobody">{recording ? "Nobody has said anything yet." : "Nobody speaks in this recording."}</p>}
      {recording && (
        <p className="heard" data-accepted={command?.accepted}>
          {command ? <><strong>{command.accepted ? "Command" : "Ignored"}</strong> “{command.text}”{command.reason && !command.accepted ? `: ${command.reason}` : ""}</> : <>Hold D{wake ? <> or say “{wake}”</> : null} to give a command</>}
        </p>
      )}
    </section>
  );
}

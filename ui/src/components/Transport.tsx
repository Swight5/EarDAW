import { useEffect, useRef } from "react";
import { onFrame } from "../loop";
import { get, use } from "../store";
import { hold, open, release, show, source, toggle, toggleListening } from "../studio";
import { barBeat, timecode } from "../time";
import { Icon } from "./Icon";

/** Time and bar, written without React: they change with every picture. */
function Clock() {
  const time = useRef<HTMLSpanElement>(null), bar = useRef<HTMLSpanElement>(null);
  useEffect(() => onFrame(() => {
    const at = source.position(), { frame } = get();
    if (time.current) time.current.textContent = timecode(at);
    if (bar.current) bar.current.textContent = (frame && barBeat(frame.beats, at, frame.meta.sample_rate)) || "–";
  }), []);
  return (
    <div className="clock" role="timer" aria-label="Playhead">
      <span ref={time} className="time">00:00.000</span>
      <span className="bar">Bar <span ref={bar}>1.1</span></span>
    </div>
  );
}

function Facts() {
  const meta = use((s) => s.frame?.meta);
  if (!meta) return null;
  return (
    <dl className="facts">
      <div><dt>Tempo</dt><dd>{meta.bpm ? `${meta.bpm.toFixed(1)}` : "–"}</dd></div>
      <div><dt>Meter</dt><dd>{meta.time_signature ? `${meta.time_signature.numerator}/${meta.time_signature.denominator}` : "–"}</dd></div>
      <div><dt>Key</dt><dd>{meta.key ? `${meta.key.tonic} ${meta.key.mode}` : "–"}</dd></div>
    </dl>
  );
}

function Pass() {
  const status = use((s) => s.frame?.meta.refinement_status), revision = use((s) => s.revision), progress = use((s) => s.progress), recording = use((s) => s.recording);
  if (!status) return null;
  const working = progress && progress.stage !== "listening" && `${progress.stage.replace(/^./, (c) => c.toUpperCase())}${progress.fraction ? ` ${Math.round(progress.fraction * 100)}%` : ""}`;
  const words = working ? working : recording ? "Listening" : status === "locked" ? "Final" : "First guesses";
  return <p className="pass" data-status={recording ? "live" : status}><span className="lamp" aria-hidden="true" />{words}<span className="revision">rev {revision}</span></p>;
}

export function Transport() {
  const playing = use((s) => s.playing), loop = use((s) => s.loop), recording = use((s) => s.recording), held = use((s) => s.held), solo = use((s) => s.solo);
  const projects = use((s) => s.projects), projectId = use((s) => s.projectId), session = use((s) => s.session), ready = use((s) => s.phase === "ready");
  const known = projects.some((p) => p.project_id === projectId);
  return (
    <header className="transport">
      <h1>StemSight</h1>
      <label className="project">
        <span className="hidden">Project</span>
        <select value={projectId ?? ""} disabled={!!recording || !projects.length} onChange={(e) => void open(e.target.value)}>
          {!known && <option value={projectId ?? ""}>{recording ? "New recording" : "No project"}</option>}
          {projects.map((p) => <option key={p.project_id} value={p.project_id}>{p.name}</option>)}
        </select>
      </label>
      <div className="buttons">
        <button className="play" aria-pressed={playing} aria-label={playing ? "Pause" : "Play"} title="Space" disabled={!ready || !!recording} onClick={toggle}>
          <Icon name={playing ? "pause" : "play"} />
        </button>
        <button aria-label="Leave the loop and the solo" title="Esc" disabled={!loop && !solo.size} aria-pressed={!!loop} onClick={release}><Icon name="loop" /></button>
      </div>
      <Clock />
      <Facts />
      <Pass />
      <div className="buttons end">
        <button className="record" aria-pressed={!!recording} title="L" onClick={() => void toggleListening()}>
          <Icon name={recording ? "stop" : "mic"} />{recording ? "Stop" : session?.simulated ? "Listen (simulated)" : "Listen"}
        </button>
        <button
          className="command" aria-pressed={held} disabled={!recording} title="Hold D"
          onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); hold(true); }} onPointerUp={() => hold(false)} onPointerCancel={() => hold(false)}
          onKeyDown={(e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) { e.preventDefault(); hold(true); } }}
          onKeyUp={(e) => (e.key === " " || e.key === "Enter") && hold(false)}
        >
          {held ? "Command mode" : "Hold to command"}
        </button>
        <button onClick={() => show("search")} disabled={!ready} title="⌘K or Ctrl K"><Icon name="search" />Search</button>
        <button onClick={() => show("export")} disabled={!ready || !!recording}><Icon name="export" />Export</button>
        <button onClick={() => show("help")} aria-label="Keys" title="?">?</button>
      </div>
    </header>
  );
}

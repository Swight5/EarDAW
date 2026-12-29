import { useEffect, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import type { TrackInfo } from "../api";
import { get, set, use } from "../store";
import { auditionSelected, auditionTarget, hintOf, placeOf, seek, setLoop, source, stage, step, stepTrack, toggleMute, toggleSolo } from "../studio";
import { pitchName } from "../time";
import { drumLanes, HEAD, pitchRange } from "../timeline/draw";
import { secOf, xOf } from "../timeline/view";
import { drumName, trackName } from "../words";

const METHODS: Record<string, string> = { exact: "exact stem", residual: "what is left over" };

function Head({ track, height }: { track: TrackInfo; height: number }) {
  const solo = use((s) => s.solo.has(track.name)), mute = use((s) => s.mute.has(track.name)), chosen = use((s) => s.track === track.name), version = use((s) => s.version);
  const share = use((s) => (track.role === "residual" ? s.frame?.residual_audit?.residual_pct : s.frame?.residual_audit?.per_track.find((t) => t.track === track.name)?.projection_pct));
  const events = source.events.of(track.name), lanes = drumLanes(events), range = pitchRange(events), lufs = track.fx_profile?.integrated_lufs?.value;
  const name = trackName(track.name);
  return (
    <li className="head" data-chosen={chosen} data-role={track.role} data-version={version} style={{ height }}>
      <button className="name" aria-pressed={chosen} onClick={() => set({ track: track.name, selected: null })}>
        <span className="swatch" aria-hidden="true" />{name}
      </button>
      <p className="about">
        {lufs != null ? `${lufs.toFixed(1)} LUFS` : METHODS[track.stem_method] ?? "–"}
        {share !== undefined && height >= 62 && <><br />{share.toFixed(1)}% of the sound</>}
      </p>
      <div className="switches">
        <button aria-pressed={solo} aria-label={`Solo ${name}`} onClick={() => toggleSolo(track.name)}>S</button>
        <button aria-pressed={mute} aria-label={`Mute ${name}`} onClick={() => toggleMute(track.name)}>M</button>
      </div>
      {lanes.length > 0 && height / lanes.length >= 11 && <ol className="lanes" aria-hidden="true">{lanes.map((d) => <li key={d}>{drumName(d)}</li>)}</ol>}
      {range && <ol className={track.role === "chords_harmony" ? "range low" : "range"} aria-hidden="true"><li>{pitchName(range[1])}</li><li>{pitchName(range[0])}</li></ol>}
    </li>
  );
}

function Hint() {
  const hint = use((s) => s.hint);
  return <div className="hint">{hint ? <><strong>{hint.title}</strong><span>{hint.detail}</span></> : <span>Click a sound to loop it alone. Click between sounds to move the playhead.</span>}</div>;
}

export function Timeline() {
  const still = useRef<HTMLCanvasElement>(null), moving = useRef<HTMLCanvasElement>(null), scroller = useRef<HTMLDivElement>(null), box = useRef<HTMLDivElement>(null);
  const tracks = use((s) => s.frame?.tracks), count = tracks?.length ?? 0;
  const [size, setSize] = useState({ row: 60, height: 480 });
  const drag = useRef<{ x: number; id: number; far: boolean } | null>(null);

  useEffect(() => {
    const detach = stage.attach(still.current!, moving.current!), area = scroller.current!, canvas = box.current!;
    const fit = () => {
      stage.resize(canvas.clientWidth, area.clientHeight);
      setSize({ row: stage.row, height: stage.height });
    };
    const watch = new ResizeObserver(fit);
    watch.observe(area);
    watch.observe(canvas);
    const wheel = (e: WheelEvent) => {
      const x = e.clientX - canvas.getBoundingClientRect().left;
      if (e.ctrlKey || e.metaKey) stage.zoomBy(Math.exp(-e.deltaY * 0.01), x);
      else if (Math.abs(e.deltaX) > Math.abs(e.deltaY) || e.shiftKey) stage.pan(e.deltaX || e.deltaY);
      else if (area.scrollHeight > area.clientHeight + 1) return;
      else stage.pan(e.deltaY);
      e.preventDefault();
    };
    canvas.addEventListener("wheel", wheel, { passive: false });
    return () => {
      detach();
      watch.disconnect();
      canvas.removeEventListener("wheel", wheel);
    };
  }, [count]);

  const at = (e: PointerEvent) => {
    const r = box.current!.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top] as const;
  };
  const down = (e: PointerEvent) => {
    if (e.button) return;
    drag.current = { x: at(e)[0], id: e.pointerId, far: false };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const move = (e: PointerEvent) => {
    const [x, y] = at(e), d = drag.current;
    if (d && (d.far || Math.abs(x - d.x) > 5)) {
      d.far = true;
      const [a, b] = [secOf(stage.view, d.x), secOf(stage.view, x)].sort((m, n) => m - n) as [number, number];
      if (!get().recording) set({ loop: [Math.max(0, a), Math.min(source.duration(), b)] });
      return;
    }
    const t = stage.at(x, y);
    box.current!.style.cursor = t ? "pointer" : "text";
    const hint = t ? (t.event && t.kind === "event" ? hintOf(t.event, t.tracks[0]!) : { title: t.title, detail: `${t.tracks.map(trackName).join(" and ")}${t.tracks.length ? ", " : ""}${placeOf(t.start)}, ${(t.end - t.start).toFixed(2)} s` }) : null;
    if (hint?.title !== get().hint?.title || hint?.detail !== get().hint?.detail) set({ hint });
  };
  const up = (e: PointerEvent) => {
    const [x, y] = at(e), d = drag.current, { loop } = get();
    drag.current = null;
    if (!d) return;
    if (d.far) return loop && loop[1] - loop[0] > 0.02 ? (setLoop(loop), seek(loop[0])) : setLoop(null);
    const t = stage.at(x, y);
    if (t) return auditionTarget(t);
    const track = tracks?.[Math.floor((y - HEAD) / stage.row)];
    if (track) set({ track: track.name, selected: null });
    seek(secOf(stage.view, x));
  };
  const key = (e: KeyboardEvent) => {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const does: Record<string, () => void> = {
      ArrowRight: () => step(1), ArrowLeft: () => step(-1), ArrowDown: () => stepTrack(1), ArrowUp: () => stepTrack(-1), Enter: auditionSelected,
      "+": () => stage.zoomBy(1.6, xOf(stage.view, source.position()), true), "=": () => stage.zoomBy(1.6, xOf(stage.view, source.position()), true),
      "-": () => stage.zoomBy(1 / 1.6, undefined, true), "0": () => stage.fit(), Home: () => seek(0), End: () => seek(source.duration() - 0.05),
    };
    const go = does[e.key];
    if (!go) return;
    e.preventDefault();
    go();
  };

  return (
    <section className="timeline" aria-label="Tracks">
      <div className="scroller" ref={scroller}>
        <div className="heads">
          <Hint />
          <ul>{tracks?.map((t) => <Head key={t.name} track={t} height={size.row} />)}</ul>
        </div>
        <div
          ref={box} className="canvas" style={{ height: size.height }} tabIndex={0} role="application" aria-label="Timeline" aria-describedby="timeline-help"
          onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerLeave={() => set({ hint: null })} onKeyDown={key}
        >
          <canvas ref={still} aria-hidden="true" />
          <canvas ref={moving} aria-hidden="true" />
        </div>
        <p id="timeline-help" className="hidden">Up and down choose a track, left and right go from sound to sound, Enter loops the sound alone, Escape goes back to the whole song.</p>
      </div>
    </section>
  );
}

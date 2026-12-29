import { useEffect, useRef, useState } from "react";
import { fps, onFrame } from "../loop";
import { use } from "../store";
import { meter, player } from "../studio";
import { alpha, colors } from "../theme";

const LOW = 25, HIGH = 20000, FLOOR = -84, BANDS = 84;
const MARKS: [number, string][] = [[50, "50"], [100, "100"], [200, "200"], [500, "500"], [1000, "1k"], [2000, "2k"], [5000, "5k"], [10000, "10k"]];
const place = (hz: number) => Math.log(hz / LOW) / Math.log(HIGH / LOW);

/** A canvas that is as sharp as the screen, and what paints it. */
function useCanvas(paint: (c: CanvasRenderingContext2D, w: number, h: number, playing: boolean) => void) {
  const ref = useRef<HTMLCanvasElement>(null), painter = useRef(paint);
  const playing = use((s) => s.playing), theme = use((s) => s.session);
  useEffect(() => {
    painter.current = paint;
  });
  useEffect(() => {
    const canvas = ref.current!, c = canvas.getContext("2d")!;
    let rest = 0;
    const draw = () => {
      const ratio = Math.min(2, devicePixelRatio || 1), w = canvas.clientWidth, h = canvas.clientHeight;
      if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
        canvas.width = Math.round(w * ratio);
        canvas.height = Math.round(h * ratio);
      }
      c.setTransform(ratio, 0, 0, ratio, 0, 0);
      painter.current(c, w, h, playing);
    };
    const watch = new ResizeObserver(draw);
    watch.observe(canvas);
    const off = onFrame(() => {
      draw();
      return playing || ++rest < 45; // let the needles fall after the sound has stopped
    });
    return () => {
      off();
      watch.disconnect();
    };
  }, [playing, theme]);
  return ref;
}

function Spectrum() {
  const now = useRef(new Float32Array(BANDS).fill(FLOOR)), top = useRef(new Float32Array(BANDS).fill(FLOOR)), data = useRef(new Float32Array(2048));
  const ref = useCanvas((c, w, h, playing) => {
    const a = player.analysers?.mix, base = h - 16, y = (db: number) => (1 - (Math.min(0, db) - FLOOR) / -FLOOR) * (base - 2) + 1;
    c.clearRect(0, 0, w, h);
    if (a && playing) a.getFloatFrequencyData(data.current);
    c.font = "500 10px 'IBM Plex Mono', monospace";
    c.textBaseline = "alphabetic";
    for (const [hz, name] of MARKS) {
      const x = Math.round(place(hz) * w);
      c.fillStyle = alpha(colors["text"] ?? "#ffffff", 0.07);
      c.fillRect(x, 0, 1, base);
      c.fillStyle = colors["muted"] ?? "#999999";
      c.fillText(name, x + 3, h - 4);
    }
    for (const db of [-60, -40, -20]) {
      c.fillStyle = alpha(colors["text"] ?? "#ffffff", 0.07);
      c.fillRect(0, Math.round(y(db)), w, 1);
    }
    const step = w / BANDS, half = (a?.context.sampleRate ?? 44100) / 2, bins = a?.frequencyBinCount ?? 2048;
    for (let i = 0; i < BANDS; i++) {
      let db = FLOOR;
      if (a && playing) {
        const first = ((LOW * (HIGH / LOW) ** (i / BANDS)) / half) * bins, last = ((LOW * (HIGH / LOW) ** ((i + 1) / BANDS)) / half) * bins;
        if (last - first < 1) {
          const n = Math.floor(first), t = first - n; // between two bins at the low end
          db = data.current[n]! * (1 - t) + (data.current[n + 1] ?? FLOOR) * t;
        } else for (let n = Math.floor(first); n < last && n < bins; n++) db = Math.max(db, data.current[n]!);
      }
      db = Math.max(FLOOR, db);
      now.current[i] = Math.max(db, now.current[i]! - 1.8);
      top.current[i] = Math.max(db, top.current[i]! - 0.35);
      const x = i * step, at = y(now.current[i]!);
      c.fillStyle = alpha(colors["text"] ?? "#ffffff", 0.38);
      c.fillRect(x, at, Math.max(1, step - 2), base - at);
      if (top.current[i]! > FLOOR + 1) {
        c.fillStyle = colors["accent"] ?? "#ffffff";
        c.fillRect(x, y(top.current[i]!), Math.max(1, step - 2), 1.5);
      }
    }
  });
  return <figure className="spectrum"><figcaption>Spectrum<small>Hz</small></figcaption><canvas ref={ref} role="img" aria-label="Spectrum of what is playing" /></figure>;
}

function Vectorscope() {
  const l = useRef(new Float32Array(2048)), r = useRef(new Float32Array(2048)), fade = useRef<HTMLCanvasElement | null>(null);
  const ref = useCanvas((c, w, h, playing) => {
    const a = player.analysers, size = Math.min(w, h), ratio = c.getTransform().a, cx = w / 2, cy = h / 2, far = size / 2 - 4;
    // the trace glows on: an own canvas that fades a little with every picture
    const trace = (fade.current ??= document.createElement("canvas"));
    if (trace.width !== c.canvas.width || trace.height !== c.canvas.height) {
      trace.width = c.canvas.width;
      trace.height = c.canvas.height;
    }
    const t = trace.getContext("2d")!;
    t.setTransform(ratio, 0, 0, ratio, 0, 0);
    t.globalCompositeOperation = "destination-out";
    t.fillStyle = "rgb(0 0 0 / .16)";
    t.fillRect(0, 0, w, h);
    t.globalCompositeOperation = "source-over";
    if (a && playing) {
      a.left.getFloatTimeDomainData(l.current);
      a.right.getFloatTimeDomainData(r.current);
      t.fillStyle = alpha(colors["accent"] ?? "#ffffff", 0.6);
      for (let i = 0; i < 2048; i += 2) {
        const side = (r.current[i]! - l.current[i]!) * 0.7071, middle = (l.current[i]! + r.current[i]!) * 0.7071;
        t.fillRect(cx + Math.max(-1, Math.min(1, side * 1.25)) * far, cy - Math.max(-1, Math.min(1, middle * 1.25)) * far, 1.2, 1.2);
      }
    }
    c.clearRect(0, 0, w, h);
    c.strokeStyle = alpha(colors["text"] ?? "#ffffff", 0.13);
    c.lineWidth = 1;
    c.beginPath();
    c.moveTo(cx, cy - far); c.lineTo(cx + far, cy); c.lineTo(cx, cy + far); c.lineTo(cx - far, cy); c.closePath();
    c.moveTo(cx - far / 2, cy - far / 2); c.lineTo(cx + far / 2, cy + far / 2);
    c.moveTo(cx + far / 2, cy - far / 2); c.lineTo(cx - far / 2, cy + far / 2);
    c.stroke();
    c.fillStyle = colors["muted"] ?? "#999999";
    c.font = "500 10px 'IBM Plex Mono', monospace";
    c.textBaseline = "middle";
    c.fillText("L", cx - far / 2 - 13, cy - far / 2 - 4);
    c.fillText("R", cx + far / 2 + 7, cy - far / 2 - 4);
    c.drawImage(trace, 0, 0, w, h);
  });
  return <figure className="scope"><figcaption>Stereo</figcaption><canvas ref={ref} role="img" aria-label="Stereo image of what is playing" /></figure>;
}

const shown = (v: number | undefined | null) => (v == null || !Number.isFinite(v) || v < -99 ? "–" : v.toFixed(1));

function Levels() {
  const held = useRef<[number, number]>([-60, -60]);
  const ref = useCanvas((c, w, h, playing) => {
    const x = (db: number) => ((Math.max(-60, Math.min(3, db)) + 60) / 63) * w, peak = playing ? meter.now?.peak : undefined;
    c.clearRect(0, 0, w, h);
    for (const side of [0, 1] as const) {
      held.current[side] = Math.max(peak?.[side] ?? -60, held.current[side] - 0.7, -60);
      const y = side * 11;
      c.fillStyle = alpha(colors["text"] ?? "#ffffff", 0.08);
      c.fillRect(0, y, w, 8);
      c.fillStyle = alpha(colors["text"] ?? "#ffffff", 0.6);
      c.fillRect(0, y, x(Math.min(-1, held.current[side])), 8);
      if (held.current[side] > -1) { // over what EBU R 128 allows
        c.fillStyle = colors["accent"] ?? "#ffffff";
        c.fillRect(x(-1), y, x(held.current[side]) - x(-1), 8);
      }
    }
    c.fillStyle = colors["muted"] ?? "#999999";
    c.font = "500 10px 'IBM Plex Mono', monospace";
    c.textBaseline = "alphabetic";
    for (const db of [-48, -36, -24, -12, -1]) {
      c.fillRect(Math.round(x(db)), 19, 1, 3);
      c.fillText(String(db), Math.min(w - 13, x(db) - 9), h - 1);
    }
  });
  const box = useRef<HTMLDListElement>(null), rate = useRef<HTMLElement>(null), whole = use((s) => s.frame?.meta.integrated_lufs);
  useEffect(() => {
    let next = 0;
    return onFrame((t) => {
      if (t < next || !box.current) return;
      next = t + 100; // ten times a second can be read, sixty cannot
      const m = meter.now, values = [m?.momentary, m?.shortTerm, m?.integrated, m?.highest];
      box.current.querySelectorAll("dd").forEach((d, i) => i < 4 && (d.textContent = shown(values[i])));
      const f = fps();
      if (rate.current && f) {
        rate.current.textContent = `${Math.round(f)} fps`;
        rate.current.dataset["fps"] = f.toFixed(2);
      }
    });
  }, []);
  return (
    <figure className="levels">
      <figcaption>Loudness<small>LUFS, true peak in dBTP</small></figcaption>
      <dl ref={box}>
        <div><dt>Moment</dt><dd>–</dd></div>
        <div><dt>Short</dt><dd>–</dd></div>
        <div><dt>So far</dt><dd>–</dd></div>
        <div><dt>Peak</dt><dd>–</dd></div>
        <div><dt>Song</dt><dd>{shown(whole)}</dd></div>
      </dl>
      <canvas ref={ref} role="img" aria-label="True peak of both sides" />
      <small className="rate" ref={rate} />
    </figure>
  );
}

export function Telemetry() {
  const [open, setOpen] = useState(true);
  return (
    <section className="telemetry" aria-label="Meters" data-open={open}>
      <button className="fold" aria-expanded={open} onClick={() => setOpen(!open)}>{open ? "Hide meters" : "Show meters"}</button>
      {open && <><Spectrum /><Vectorscope /><Levels /></>}
    </section>
  );
}

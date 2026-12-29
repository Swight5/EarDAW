/** Paints the tracks. Everything that can be clicked is noted in `targets` while it is drawn. */

import type { Chord, DrumHit, Finding, Frame, Note, Sfx, SoundEvent, Speech, Unclassified } from "../api";
import type { Snap } from "../motion";
import { firstAt, type Events } from "../scene";
import { alpha, colorOf, colors } from "../theme";
import type { Bar } from "../time";
import { checkName, title } from "../words";
import type { Peaks } from "./peaks";
import { barStep, secOf, xOf, type View } from "./view";

export const SECTIONS = 22, RULER = 24, FINDINGS = 22, HEAD = SECTIONS + RULER + FINDINGS, PAD = 7, PILLS = 22, NAMES = 28;

export interface Target {
  x: number;
  y: number;
  w: number;
  h: number;
  start: number;
  end: number;
  tracks: string[];
  id: string;
  kind: "event" | "word" | "bar" | "section" | "finding";
  title: string;
  event?: SoundEvent;
}

/** An event on its way from a draft to its final place. */
export interface Flight { from: SoundEvent | null; order: number; snap: Snap }

export interface Picture {
  view: View;
  height: number;
  row: number;
  frame: Frame;
  events: Events;
  bars: Bar[];
  peaks: ReadonlyMap<string, Peaks>;
  findings: readonly Finding[];
  heard: (track: string) => boolean;
  flights: ReadonlyMap<string, Flight>;
  ghosts: readonly { event: SoundEvent; track: string; order: number; snap: Snap }[];
}

type Ctx = CanvasRenderingContext2D;
export const LABEL = "500 11px 'Archivo Variable', system-ui, sans-serif";
const NUMBERS = "500 11px 'IBM Plex Mono', ui-monospace, monospace";
const DRUM_ORDER = ["crash", "cymbal", "ride", "perc", "percussion", "clap", "hihat_open", "hihat", "hihat_closed", "tom", "snare", "kick"];

/** The drums of a track from top to bottom. */
export function drumLanes(events: readonly SoundEvent[]): string[] {
  const there = new Set(events.flatMap((e) => (e.type === "drum_hit" ? [e.drum] : [])));
  const place = (d: string) => (DRUM_ORDER.indexOf(d) + 1 || 0.5);
  return [...there].sort((a, b) => place(a) - place(b));
}

export function pitchRange(events: readonly SoundEvent[]): [number, number] | null {
  let lo = 128, hi = -1;
  for (const e of events)
    if (e.type === "note") {
      lo = Math.min(lo, e.midi_pitch);
      hi = Math.max(hi, e.midi_pitch);
    }
  if (hi < 0) return null;
  const more = Math.max(0, 7 - (hi - lo));
  return [lo - Math.floor(more / 2), hi + Math.ceil(more / 2)];
}

/** Grid, waveforms and the lanes above the tracks: what stays while events move. */
export function drawBase(c: Ctx, p: Picture, targets: Target[]) {
  const { view: v, row } = p, w = v.width, line = colors["text"]!;
  c.fillStyle = colors["background"]!;
  c.fillRect(0, 0, w, p.height);
  c.fillStyle = colors["surface"]!;
  c.fillRect(0, 0, w, HEAD);
  const last = secOf(v, w);
  // bars and beats
  const visible = p.bars.filter((b) => b.end > v.start && b.start < last);
  const perBar = visible.length ? ((visible[0]!.end - visible[0]!.start) * v.scale) : 0, step = barStep(perBar);
  c.font = NUMBERS;
  c.textBaseline = "middle";
  c.fillStyle = alpha(line, 0.035);
  if (perBar > 60) {
    const rate = p.frame.meta.sample_rate;
    for (const [sample, , beat] of p.frame.beats) {
      const x = xOf(v, sample / rate);
      if (beat !== 1 && x >= 0 && x <= w) c.fillRect(Math.round(x), HEAD, 1, p.height);
    }
  }
  for (const b of visible) {
    const x = Math.round(xOf(v, b.start)), labelled = (b.bar - 1) % step === 0;
    c.fillStyle = alpha(line, labelled ? 0.11 : 0.05);
    if (labelled || perBar > 7) c.fillRect(x, SECTIONS + (labelled ? 5 : 16), 1, p.height);
    c.fillStyle = colors["muted"]!;
    if (labelled && x < w - 22) c.fillText(String(b.bar), x + 5, SECTIONS + RULER / 2 + 1);
    targets.push({ x, y: SECTIONS, w: (b.end - b.start) * v.scale, h: RULER, start: b.start, end: b.end, tracks: [], id: `bar ${b.bar}`, kind: "bar", title: `Bar ${b.bar}` });
  }
  // parts of the song
  c.font = LABEL;
  p.frame.timeline_sections.forEach((s, i) => {
    const x = xOf(v, s.start_sec), width = (s.end_sec - s.start_sec) * v.scale;
    if (x > w || x + width < 0) return;
    c.fillStyle = alpha(line, i % 2 ? 0.05 : 0.09);
    c.fillRect(x, 0, width - 1, SECTIONS - 1);
    const name = s.label && s.label !== "unknown" ? s.label.replace(/^./, (l) => l.toUpperCase()) : `Part ${s.group}`;
    write(c, name, Math.max(x, 0) + 7, SECTIONS / 2, x + width - Math.max(x, 0) - 12, colors["text"]!);
    targets.push({ x, y: 0, w: width, h: SECTIONS, start: s.start_sec, end: s.end_sec, tracks: [], id: s.id, kind: "section", title: name });
  });
  // what is wrong with the mix, at its place
  const top = SECTIONS + RULER;
  for (const f of p.findings) {
    const from = f.start_sec ?? 0, to = f.end_sec ?? p.frame.meta.duration_sec, x = xOf(v, from), width = Math.max(18, (to - from) * v.scale);
    if (x > w || x + width < 0) continue;
    const left = Math.max(x, 0);
    c.fillStyle = alpha(colors["accent"]!, f.severity === "info" ? 0.1 : 0.17);
    c.fillRect(x, top + 2, width, FINDINGS - 5);
    c.fillStyle = colors["accent"]!;
    c.fillRect(x, top + 2, 2, FINDINGS - 5);
    warn(c, left + 8, top + FINDINGS / 2 - 1);
    write(c, checkName(f.check), left + 24, top + FINDINGS / 2, x + width - left - 30, colors["text"]!);
    targets.push({ x, y: top, w: width, h: FINDINGS, start: from, end: to, tracks: f.tracks, id: f.id, kind: "finding", title: checkName(f.check) });
  }
  c.fillStyle = alpha(line, 0.09);
  for (const y of [SECTIONS - 1, top - 1, HEAD - 1]) c.fillRect(0, y, w, 1);
  p.frame.tracks.forEach((t, i) => {
    const y = HEAD + i * row;
    c.fillStyle = alpha(line, 0.09);
    c.fillRect(0, Math.round(y + row) - 1, w, 1);
    const peaks = p.peaks.get(t.name);
    if (peaks) {
      c.globalAlpha = p.heard(t.name) ? 1 : 0.3;
      wave(c, v, peaks, p.frame.meta.sample_rate, y + PAD, row - 2 * PAD, alpha(colorOf(t.role), 0.3));
      c.globalAlpha = 1;
    }
  });
}

function wave(c: Ctx, v: View, peaks: Peaks, rate: number, y: number, h: number, color: string) {
  // every track fills its row: a quiet one would be a flat line. Its loudness stands next to its name.
  const middle = y + h / 2, tall = (h / 2) * (32767 / peaks.loudest), per = rate / v.scale;
  const end = Math.min(v.width, xOf(v, (peaks.buckets * 256) / rate));
  c.fillStyle = color;
  c.beginPath();
  for (let x = 0; x < end; x++) {
    const [lo, hi] = peaks.between((v.start * v.scale + x) * per, (v.start * v.scale + x + 1) * per);
    c.rect(x, middle - hi * tall, 1, Math.max(0.6, (hi - lo) * tall));
  }
  c.fill();
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Notes, hits, chords, words and sounds. */
export function drawEvents(c: Ctx, p: Picture, targets: Target[]) {
  const { view: v, row } = p, last = secOf(v, v.width);
  c.textBaseline = "middle";
  p.frame.tracks.forEach((t, i) => {
    const all = p.events.of(t.name), y = HEAD + i * row, color = colorOf(t.role);
    if (!all.length) return;
    c.save();
    c.beginPath();
    c.rect(0, y, v.width, row - 1);
    c.clip();
    const quiet = p.heard(t.name) ? 1 : 0.3;
    const chords = all.some((e) => e.type === "chord"), range = pitchRange(all), lanes = drumLanes(all);
    const painter = new Row(c, p, targets, t.name, color, y + PAD, row - 2 * PAD - 1, chords, range, lanes, quiet);
    // long events may begin far to the left
    const from = Math.max(0, firstAt(all, v.start - 30)), to = firstAt(all, last);
    for (let n = from; n < to; n++) if (all[n]!.end_sec >= v.start - 0.5) painter.event(all[n]!);
    for (const g of p.ghosts) if (g.track === t.name) painter.ghost(g.event, 1 - g.snap.fade(g.order));
    c.restore();
  });
}

class Row {
  private taken = [-1e9, -1e9];
  constructor(
    private readonly c: Ctx, private readonly p: Picture, private readonly targets: Target[], private readonly track: string, private readonly color: string,
    private readonly y: number, private readonly h: number, private readonly chords: boolean, private readonly range: [number, number] | null,
    private readonly lanes: string[], private readonly quiet: number,
  ) {}

  ghost(e: SoundEvent, a: number) {
    if (a <= 0.01) return;
    this.c.globalAlpha = a * 0.5 * this.quiet;
    const x = xOf(this.p.view, e.start_sec), w = Math.max(2, (e.end_sec - e.start_sec) * this.p.view.scale), [y, h] = this.place(e);
    this.c.strokeStyle = this.color;
    this.c.strokeRect(x + 0.5, y + 0.5, w, h - 1);
  }

  event(e: SoundEvent) {
    const v = this.p.view, flight = this.p.flights.get(e.id);
    let x = xOf(v, e.start_sec), w = (e.end_sec - e.start_sec) * v.scale, [y, h] = this.place(e), a = this.quiet;
    if (flight) {
      const t = flight.snap.at(flight.order);
      if (flight.from) {
        const [fy, fh] = this.place(flight.from);
        x = lerp(xOf(v, flight.from.start_sec), x, t);
        w = Math.max(1, lerp((flight.from.end_sec - flight.from.start_sec) * v.scale, w, t));
        y = lerp(fy, y, t);
        h = Math.max(1, lerp(fh, h, t));
      } else {
        a *= flight.snap.fade(flight.order);
        const grown = Math.max(0.02, t);
        y += (h * (1 - grown)) / 2;
        h *= grown;
      }
    }
    this.c.globalAlpha = a;
    switch (e.type) {
      case "note": return this.note(e, x, y, w, h);
      case "drum_hit": return this.hit(e, x, y, h);
      case "chord": return this.chord(e, x, y, w, h);
      case "speech": return this.speech(e, x, y, w, h);
      case "sfx":
      case "unclassified": return this.badge(e, x, y, w, h);
    }
  }

  /** Top and height of an event in this row. */
  private place(e: SoundEvent): [number, number] {
    if (e.type === "drum_hit") {
      const lane = this.h / Math.max(1, this.lanes.length), at = Math.max(0, this.lanes.indexOf(e.drum));
      const tall = Math.max(4, (lane - 3) * (0.45 + (0.55 * e.velocity) / 127));
      return [this.y + at * lane + (lane - tall) / 2, tall];
    }
    if (e.type === "note" && this.range) {
      const top = this.y + (this.chords ? PILLS + 2 : 0), space = this.h - (this.chords ? PILLS + 2 : 0);
      const one = space / (this.range[1] - this.range[0] + 1), tall = Math.min(9, Math.max(2.5, one - 0.5));
      return [top + (this.range[1] - e.midi_pitch + 0.5) * one - tall / 2, tall];
    }
    if (e.type === "chord") return [this.y, PILLS - 2];
    if (e.type === "speech") return [this.y + this.h / 2 - 11, 22];
    return [this.y + NAMES, this.h - NAMES];
  }

  private target(e: SoundEvent, x: number, y: number, w: number, h: number, more: Partial<Target> = {}) {
    this.targets.push({ x: x - 2, y: y - 2, w: w + 4, h: h + 4, start: e.start_sec, end: e.end_sec, tracks: [this.track], id: e.id, kind: "event", title: title(e), event: e, ...more });
  }

  /** Filled when it is final, an outline while it is a guess. */
  private box(e: SoundEvent, x: number, y: number, w: number, h: number, r: number, strength = 1) {
    const c = this.c;
    c.beginPath();
    c.roundRect(x, y, w, h, Math.min(r, h / 2, w / 2));
    c.fillStyle = alpha(this.color, e.status === "draft" ? 0.16 : strength);
    c.fill();
    if (e.status === "draft") {
      c.strokeStyle = alpha(this.color, 0.85);
      c.lineWidth = 1;
      c.stroke();
    }
  }

  private note(e: Note, x: number, y: number, w: number, h: number) {
    const wide = Math.max(2, w - 1);
    this.box(e, x, y, wide, h, 2, 0.55 + (0.45 * e.velocity) / 127);
    this.target(e, x, y, wide, h);
  }

  private hit(e: DrumHit, x: number, y: number, h: number) {
    const wide = Math.min(6, Math.max(2, this.p.view.scale * 0.05));
    this.box(e, x, y, wide, h, 1.5, 0.95);
    this.target(e, x, y, wide, h);
  }

  private chord(e: Chord, x: number, y: number, w: number, h: number) {
    // major is solid, minor is hollow, everything else is in between: told apart without a second hue
    const major = e.quality === "maj" || e.quality.startsWith("maj") || e.quality === "7", minor = e.quality.startsWith("min");
    const wide = Math.max(3, w - 2), solid = major && e.status !== "draft", c = this.c;
    this.box(e, x + 1, y, wide, h, 4, major ? 0.92 : minor ? 0.2 : 0.45);
    if (!major && e.status !== "draft") {
      c.strokeStyle = alpha(this.color, 0.8);
      c.lineWidth = 1;
      c.stroke();
    }
    c.font = "600 12px 'Archivo Variable', system-ui, sans-serif";
    const left = Math.max(x + 1, 0);
    write(c, e.symbol, left + 7, y + h / 2 + 0.5, x + wide - left - 8, solid ? colors["background"]! : colors["text"]!);
    this.target(e, x, y, wide, h);
  }

  private speech(e: Speech, x: number, y: number, w: number, h: number) {
    const c = this.c, v = this.p.view;
    this.box(e, x, y - 3, w, h + 6, 4, 0.12);
    c.font = "500 12px 'Archivo Variable', system-ui, sans-serif";
    this.target(e, x, y - 3, w, h + 6, { title: `“${e.text}”` });
    const roomy = e.words.length > 0 && e.words.every((word) => (word.end_sec - word.start_sec) * v.scale > c.measureText(word.text).width * 0.9);
    if (!roomy) {
      const inside = c.measureText(e.text).width <= w - 12, at = inside ? Math.max(x, 0) + 6 : x + w + 7;
      if (inside || at > this.taken[0]!) write(c, e.text, at, y + h / 2, (inside ? x + w : v.width) - at - 4, colors["text"]!);
    }
    e.words.forEach((word, i) => {
      const wx = xOf(v, word.start_sec), ww = Math.max(3, (word.end_sec - word.start_sec) * v.scale - 1);
      c.fillStyle = alpha(this.color, e.status === "draft" ? 0.3 : 0.75);
      if (roomy) {
        c.beginPath();
        c.roundRect(wx, y, ww, h, 3);
        c.fill();
        c.fillStyle = e.status === "draft" ? colors["text"]! : colors["background"]!;
        c.textAlign = "center";
        c.fillText(word.text, wx + ww / 2, y + h / 2 + 0.5, ww);
        c.textAlign = "left";
      } else c.fillRect(wx, y + h + 5, ww, 2);
      this.target(e, wx, y, ww, h, { start: word.start_sec, end: word.end_sec, id: `${e.id}/${i}`, kind: "word", title: `“${word.text}”` });
    });
  }

  private badge(e: Sfx | Unclassified, x: number, y: number, w: number, h: number) {
    const c = this.c, wide = Math.max(4, w), unknown = e.type === "unclassified";
    this.box(e, x, y, wide, h, 3, unknown ? 0.12 : 0.22);
    if (unknown) hatch(c, x, y, wide, h, alpha(colors["text"]!, 0.5));
    c.strokeStyle = unknown ? colors["text"]! : this.color;
    c.lineWidth = 1;
    c.setLineDash(unknown ? [3, 3] : []);
    c.stroke();
    c.setLineDash([]);
    c.font = LABEL;
    // on a track with notes the pattern says enough, and the name is in the corner while the pointer is on it
    const name = unknown && this.track !== "residual" ? "?" : title(e), width = c.measureText(name).width;
    // the name stands above the sound, on the first line that is free
    const at = Math.max(4, Math.min(x, this.p.view.width - width - 4)), free = this.taken.findIndex((end) => end < at);
    if (free >= 0) {
      this.taken[free] = at + width + 10;
      const line = this.y + NAMES - 8 - free * 14;
      c.fillStyle = colors["text"]!;
      c.fillText(name, at, line);
      this.target(e, at, line - 7, width, 14);
    }
    this.target(e, x, y, wide, h);
  }
}

/** Text that ends with … when there is no room for it, and nothing when there is none at all. */
function write(c: Ctx, text: string, x: number, y: number, room: number, color: string) {
  c.fillStyle = color;
  c.textBaseline = "middle";
  if (c.measureText(text).width <= room) return c.fillText(text, x, y);
  let n = text.length - 1;
  while (n > 0 && c.measureText(`${text.slice(0, n)}…`).width > room) n--;
  if (n > 1) c.fillText(`${text.slice(0, n)}…`, x, y);
}

function warn(c: Ctx, x: number, y: number) {
  c.beginPath();
  c.moveTo(x + 5, y - 5);
  c.lineTo(x + 11, y + 5);
  c.lineTo(x - 1, y + 5);
  c.closePath();
  c.fill();
  c.fillStyle = colors["surface"]!;
  c.fillRect(x + 4.4, y - 2, 1.4, 3.6);
  c.fillRect(x + 4.4, y + 2.6, 1.4, 1.4);
}

function hatch(c: Ctx, x: number, y: number, w: number, h: number, color: string) {
  c.save();
  c.clip();
  c.strokeStyle = color;
  c.lineWidth = 1;
  const from = Math.max(x - h, -h), to = Math.min(x + w, c.canvas.width);
  c.beginPath();
  for (let i = from - (from % 6); i < to; i += 6) {
    c.moveTo(i, y + h);
    c.lineTo(i + h, y);
  }
  c.stroke();
  c.restore();
  c.beginPath();
  c.roundRect(x, y, w, h, 3);
}

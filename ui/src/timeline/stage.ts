/** The two canvases of the timeline: one that is painted when something changes, and one for the playhead. */

import { onFrame, wake } from "../loop";
import { glide, snap } from "../motion";
import type { News } from "../scene";
import * as store from "../store";
import { alpha, colors } from "../theme";
import { bars, type Bar } from "../time";
import { audible } from "../audio/player";
import type { SoundEvent } from "../api";
import { drawBase, drawEvents, HEAD, SECTIONS, type Flight, type Target } from "./draw";
import type { Peaks } from "./peaks";
import type { Events } from "../scene";
import { clamp, reveal, secOf, whole, xOf, zoom, type View } from "./view";

export interface Source {
  events: Events;
  peaks: Map<string, Peaks>;
  position: () => number;
  duration: () => number;
}

export class Stage {
  view: View = { start: 0, scale: 10, width: 800 };
  targets: Target[] = [];
  bars: Bar[] = [];
  row = 60;
  height = 400;
  private targetsOfBase: Target[] = [];
  private readonly base = document.createElement("canvas");
  private still: CanvasRenderingContext2D | null = null;
  private moving: CanvasRenderingContext2D | null = null;
  private stale = { base: true, events: true, top: true };
  private fitted = true;
  private follow = true;
  private stopGliding = () => {};
  private flights = new Map<string, Flight>();
  private ghosts: { event: SoundEvent; track: string; order: number; snap: Flight["snap"] }[] = [];
  private ratio = 1;
  /** How long the last full painting took, in ms. */
  cost = 0;

  constructor(private readonly source: Source) {
    let last = store.get();
    store.subscribe(() => {
      const now = store.get();
      if (now.frame !== last.frame && now.frame) this.bars = bars(now.frame.beats, now.frame.meta.sample_rate, now.frame.meta.duration_sec);
      if (now.frame !== last.frame || now.report !== last.report || now.solo !== last.solo || now.mute !== last.mute) this.repaint();
      if (now.projectId !== last.projectId) this.fitted = true;
      if (now.version !== last.version) this.stale.events = true;
      if (now.playing && !last.playing) this.follow = true;
      this.stale.top = true;
      last = now;
      wake();
    });
  }

  attach(still: HTMLCanvasElement, moving: HTMLCanvasElement): () => void {
    this.still = still.getContext("2d", { alpha: false });
    this.moving = moving.getContext("2d");
    this.repaint();
    return onFrame(() => this.frame());
  }

  repaint() {
    this.stale = { base: true, events: true, top: true };
    wake();
  }

  resize(width: number, height: number) {
    const tracks = Math.max(1, store.get().frame?.tracks.length ?? 7);
    this.row = Math.max(48, Math.floor((height - HEAD) / tracks));
    this.height = HEAD + this.row * tracks;
    this.ratio = Math.min(2, window.devicePixelRatio || 1);
    for (const canvas of [this.still?.canvas, this.moving?.canvas, this.base]) {
      if (!canvas) continue;
      canvas.width = Math.round(width * this.ratio);
      canvas.height = Math.round(this.height * this.ratio);
    }
    this.view = { ...this.view, width };
    this.repaint();
  }

  private get duration() {
    return Math.max(1, this.source.duration());
  }

  private to(view: View, slowly = true) {
    this.fitted = view.scale <= whole(view.width, this.duration).scale * 1.0001;
    const show = (v: View) => {
      this.view = v;
      this.repaint();
    };
    this.stopGliding();
    if (slowly) this.stopGliding = glide(this.view, view, show);
    else show(view);
  }

  zoomBy(factor: number, x = this.view.width / 2, slowly = false) {
    this.to(zoom(this.view, factor, x, this.duration), slowly);
  }

  pan(pixels: number) {
    this.follow = false;
    this.to(clamp({ ...this.view, start: this.view.start + pixels / this.view.scale }, this.duration), false);
  }

  fit() {
    this.to(whole(this.view.width, this.duration));
  }

  reveal(start: number, end: number) {
    const next = reveal(this.view, start, end, this.duration);
    if (next !== this.view) this.to(next);
  }

  /** The changes of a revision, played as movement. */
  play(news: News) {
    if (!news.moves.length && !news.gone.length) return;
    const span = secOf(this.view, this.view.width) - this.view.start, place = (e: SoundEvent) => Math.min(1, Math.max(0, (e.start_sec - this.view.start) / span));
    const ids: string[] = [];
    const draw = () => {
      this.stale.events = true;
      wake();
    };
    const wave = snap(draw, () => {
      ids.forEach((id) => this.flights.get(id)?.snap === wave && this.flights.delete(id));
      this.ghosts = this.ghosts.filter((g) => g.snap !== wave);
      draw();
    });
    for (const m of news.moves) {
      this.flights.set(m.event.id, { from: m.from, order: place(m.event), snap: wave });
      ids.push(m.event.id);
    }
    const moved = new Set(news.moves.map((m) => m.from));
    for (const g of news.gone) if (!moved.has(g.event)) this.ghosts.push({ ...g, order: place(g.event), snap: wave });
  }

  private frame(): boolean {
    const s = store.get();
    if (!this.still || !this.moving || !s.frame) return false;
    if (this.fitted) {
      const all = whole(this.view.width, this.duration);
      if (all.scale !== this.view.scale || this.view.start) {
        this.view = all;
        this.stale.base = true;
      }
    }
    const at = this.source.position();
    if (s.playing && this.follow && !this.fitted) this.keepUp(at);
    if (this.stale.base || this.stale.events) this.paint(s);
    if (s.playing || this.stale.top) this.top(s, at);
    this.stale = { base: false, events: false, top: false };
    return s.playing || this.flights.size > 0 || this.ghosts.length > 0;
  }

  /** Turns the page when the playhead reaches its end. */
  private keepUp(at: number) {
    const x = xOf(this.view, at);
    if (x >= 0 && x <= this.view.width * 0.94) return;
    this.view = clamp({ ...this.view, start: at - (this.view.width * 0.06) / this.view.scale }, this.duration);
    this.stale.base = true;
  }

  private paint(s: store.State) {
    const begun = performance.now(), frame = s.frame!;
    const picture = {
      view: this.view, height: this.height, row: this.row, frame, events: this.source.events, bars: this.bars, peaks: this.source.peaks, findings: s.report?.findings ?? [],
      heard: (t: string) => audible(t, s), flights: this.flights, ghosts: this.ghosts,
    };
    if (this.stale.base) {
      const c = this.base.getContext("2d", { alpha: false })!;
      c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
      this.targetsOfBase = [];
      drawBase(c, picture, this.targetsOfBase);
    }
    const c = this.still!;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.drawImage(this.base, 0, 0);
    c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    this.targets = [...this.targetsOfBase];
    drawEvents(c, picture, this.targets);
    this.cost = performance.now() - begun;
  }

  /** Playhead, loop, selection and what the search has found. */
  private top(s: store.State, at: number) {
    const c = this.moving!, v = this.view, lamp = colors["accent"]!;
    c.setTransform(this.ratio, 0, 0, this.ratio, 0, 0);
    c.clearRect(0, 0, v.width, this.height);
    const row = (track: string | null) => s.frame!.tracks.findIndex((t) => t.name === track);
    if (s.track && row(s.track) >= 0) {
      c.fillStyle = alpha(lamp, 0.045);
      c.fillRect(0, HEAD + row(s.track) * this.row, v.width, this.row - 1);
    }
    if (s.loop) {
      const x = xOf(v, s.loop[0]), w = Math.max(2, (s.loop[1] - s.loop[0]) * v.scale);
      c.fillStyle = alpha(lamp, 0.08);
      c.fillRect(x, SECTIONS, w, this.height);
      c.fillStyle = alpha(lamp, 0.9);
      c.fillRect(x, SECTIONS, w, 2);
      c.fillRect(x, SECTIONS, 1, 10);
      c.fillRect(x + w - 1, SECTIONS, 1, 10);
    }
    c.strokeStyle = alpha(lamp, 0.95);
    c.lineWidth = 1.5;
    for (const m of s.marks) {
      const x = xOf(v, m.start_sec), w = Math.max(5, (m.end_sec - m.start_sec) * v.scale);
      if (x > v.width || x + w < 0) continue;
      const rows = m.tracks.map(row).filter((r) => r >= 0);
      if (!rows.length) c.strokeRect(x, SECTIONS + 2, w, HEAD - SECTIONS - 4);
      for (const r of rows) {
        // boxes around many short sounds would hide them, so these are underlined
        if (w < 14) {
          c.fillStyle = alpha(lamp, 0.95);
          c.fillRect(x, HEAD + (r + 1) * this.row - 5, Math.max(2, w - 1), 3);
        } else c.strokeRect(x - 1, HEAD + r * this.row + 3, w + 2, this.row - 7);
      }
    }
    const chosen = s.selected && this.targets.find((t) => t.id === s.selected);
    if (chosen) {
      c.strokeStyle = colors["text"]!;
      c.lineWidth = 1.5;
      c.beginPath();
      c.roundRect(chosen.x - 1, chosen.y - 1, chosen.w + 2, chosen.h + 2, 4);
      c.stroke();
    }
    const x = Math.round(xOf(v, at)) + 0.5;
    if (x >= 0 && x <= v.width) {
      c.fillStyle = lamp;
      c.fillRect(x - 0.5, SECTIONS, 1, this.height);
      c.beginPath();
      c.moveTo(x - 5, SECTIONS);
      c.lineTo(x + 5, SECTIONS);
      c.lineTo(x, SECTIONS + 8);
      c.fill();
    }
  }

  /** What is at a point. The smallest thing wins, so that a word can be clicked inside its sentence. */
  at(x: number, y: number): Target | null {
    let best: Target | null = null;
    for (const t of this.targets) if (x >= t.x && x <= t.x + t.w && y >= t.y && y <= t.y + t.h && (!best || t.w * t.h <= best.w * best.h)) best = t;
    return best;
  }
}

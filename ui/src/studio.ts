/** What the page does. The components show the store and call these functions. */

import { api, ApiError, Feed, soundUrl, type Frame, type Hit, type Message, type Recording, type SoundEvent, type TrackInfo } from "./api";
import { Player } from "./audio/player";
import type { Reading } from "./audio/loudness";
import { wake } from "./loop";
import { Events } from "./scene";
import { get, set, type Panel, type Toast } from "./store";
import { applyTheme } from "./theme";
import { Peaks } from "./timeline/peaks";
import type { Target } from "./timeline/draw";
import { Stage } from "./timeline/stage";
import { barBeat, timecode } from "./time";
import { detail, title, trackName } from "./words";

const EMPTY = ["drums", "bass", "chords_harmony", "melody_lead", "vocals", "sfx_foley", "residual"];

export const player = new Player();
export const source = {
  events: new Events(),
  peaks: new Map<string, Peaks>(),
  position: () => (get().recording ? source.duration() : player.position()),
  duration: () => Math.max(get().frame?.meta.duration_sec ?? 0, last),
};
export const stage = new Stage(source);
export const meter: { now: Reading | null } = { now: null };
let last = 0; // the end of the last event: a recording is longer than its file says for a moment
let feed: Feed | null = null;
let opening = 0;

const why = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : String(e));

let toasts = 0;
export function tell(text: string, kind: Toast["kind"] = "info") {
  const t = { id: ++toasts, kind, text };
  set({ toasts: [...get().toasts.filter((o) => o.text !== text).slice(-2), t] });
  setTimeout(() => dismiss(t.id), kind === "problem" ? 12000 : 6000);
}
export const dismiss = (id: number) => set({ toasts: get().toasts.filter((t) => t.id !== id) });
export const say = (spoken: string) => set({ spoken });
const failed = (e: unknown) => tell(why(e), "problem");

export async function begin() {
  player.onState = (playing) => {
    set({ playing });
    wake();
  };
  player.onReading = (r) => (meter.now = r);
  player.onError = (m) => tell(`The sound cannot be played: ${m}`, "problem");
  try {
    const session = await api.session();
    applyTheme(session.theme.colors);
    await Promise.all(["500 12px 'Archivo Variable'", "500 11px 'IBM Plex Mono'"].map((f) => document.fonts.load(f)));
    set({ session, recording: session.recording });
    if (session.microphone.problem) tell(session.microphone.problem, "problem");
    feed = new Feed(hear, (open) => set({ live: open ? "open" : ["open", "lost"].includes(get().live) ? "lost" : "late" }));
    // What is on the disk needs no live connection. A recording that goes on does, and comes with its first message.
    if (!session.recording) {
      const projects = await api.projects().catch(() => null);
      if (projects && !get().projectId && !get().recording) hear({ type: "projects", projects });
    }
  } catch (e) {
    set({ phase: "failed", problem: why(e) });
  }
}

const emptyFrame = (project_id: string): Frame => ({
  project_id,
  meta: {
    duration_sec: 0, duration_samples: 0, sample_rate: 44100, channels: 2, bpm: null, time_signature: null, key: null, integrated_lufs: null, true_peak_dbtp: null,
    revision_id: 0, refinement_status: "draft", locked_until_sample: 0,
  },
  timeline_sections: [], residual_audit: null, beats: [],
  tracks: EMPTY.map((name) => ({ name, role: name, stem_method: "", stem_audio_path: null, event_count: 0, fx_profile: null })),
});

export async function open(projectId: string) {
  const ticket = ++opening;
  player.pause();
  set({ projectId, phase: "loading", solo: new Set(), mute: new Set(), loop: null, marks: [], selected: null, report: null, command: null });
  try {
    const { frame, events, critique } = await api.scene(projectId);
    if (ticket !== opening) return;
    source.events = new Events(events);
    source.peaks = new Map();
    last = 0;
    set({ frame, report: critique, phase: "ready", version: get().version + 1, revision: frame.meta.revision_id, track: frame.tracks[0]?.name ?? null });
    feed?.watch(projectId, frame.meta.revision_id);
    const loading = player.load(frame.tracks.filter(sounds).map((t) => ({ name: t.name, url: soundUrl(projectId, t.name) })));
    await Promise.all([loading, ...frame.tracks.filter(sounds).map(async (t) => source.peaks.set(t.name, new Peaks(await api.peaks(projectId, t.name))))]);
    if (ticket === opening) stage.repaint();
  } catch (e) {
    if (ticket === opening) set({ phase: "failed", problem: why(e) });
  }
}

function openRecording(r: Recording) {
  opening++;
  player.pause();
  source.events = new Events();
  source.peaks = new Map();
  last = 0;
  set({
    recording: r, projectId: r.project_id, frame: emptyFrame(r.project_id), phase: "ready", version: get().version + 1, revision: 0, report: null, command: null,
    solo: new Set(), mute: new Set(), loop: null, marks: [], selected: null, track: "drums",
  });
  feed?.watch(r.project_id, 0);
}

function hear(m: Message) {
  const s = get();
  switch (m.type) {
    case "hello":
      set({ projects: m.projects, recording: m.recording });
      if (m.recording && m.recording.project_id !== s.projectId) return openRecording(m.recording);
      if (s.projectId && m.projects.some((p) => p.project_id === s.projectId)) return;
      return openNewest();
    case "projects":
      set({ projects: m.projects });
      if (!s.projectId) openNewest();
      return;
    case "revision": {
      const news = source.events.apply(m.changes);
      for (const move of news.moves) last = Math.max(last, move.event.end_sec);
      feed?.at(m.revision_id);
      stage.play(news);
      return set({ version: get().version + 1, revision: m.revision_id });
    }
    case "frame":
      set({ frame: m.frame, revision: Math.max(s.revision, m.frame.meta.revision_id) });
      return void grow(m.frame);
    case "critique": return set({ report: m.report });
    case "replaced": return s.projectId ? void open(s.projectId) : undefined;
    case "gone":
      tell("This project is not there any more.");
      set({ projectId: null, frame: null, phase: "empty" });
      return openNewest();
    case "error": return tell(m.error, "problem");
    case "listen_started":
      openRecording({ project_id: m.project_id, device: m.device, max_minutes: m.max_minutes });
      if (m.no_commands) tell(m.no_commands);
      return;
    case "listen_finished":
      set({ recording: null, progress: null, held: false });
      tell("The recording is finished and saved.");
      return void open(m.project_id);
    case "listen_failed":
      set({ recording: null, progress: null, held: false });
      return tell(`The recording ended: ${m.error}`, "problem");
    case "listen_note": return tell(m.message);
    case "analysis_progress": return set({ progress: m.fraction >= 1 ? null : { stage: m.stage, fraction: m.fraction } });
    case "audio_gap": return tell(`${(m.lost_sec * 1000).toFixed(0)} ms of sound were lost at ${timecode(m.start_sec)}. The project shows where.`, "problem");
    case "voice_command": {
      const { accepted, action, by, reason, at_sec, text } = m;
      set({ command: { accepted, action, by, reason, at_sec, text } });
      return say(accepted ? `Command heard: ${text}` : `Not a command: ${reason ?? ""}`);
    }
  }
}

function openNewest() {
  const newest = [...get().projects].sort((a, b) => b.changed - a.changed)[0];
  if (newest) void open(newest.project_id);
  else set({ phase: "empty" });
}

/** What is left over can always be heard: it is worked out, not stored. */
const sounds = (t: TrackInfo) => t.stem_audio_path !== null || t.name === "residual";

let growing = false;
/** Waveforms of a recording that goes on: only what is new. */
async function grow(frame: Frame) {
  if (growing || !get().recording) return;
  growing = true;
  try {
    await Promise.all(frame.tracks.filter(sounds).map(async (t) => {
      const known = source.peaks.get(t.name), first = Math.max(0, (known?.buckets ?? 0) - 1);
      const more = await api.peaks(frame.project_id, t.name, first);
      if (frame.project_id === get().projectId && more.length) source.peaks.set(t.name, known ? known.with(first, more) : new Peaks(more));
    }));
    stage.repaint();
  } catch {
    // a stem that has not begun yet; the next frame asks again
  } finally {
    growing = false;
  }
}

// -- playing ---------------------------------------------------------------------------------------------------

export function toggle() {
  if (get().recording) return tell("The sound can be played when the recording is finished.");
  if (!get().frame) return;
  if (get().playing) player.pause();
  else void player.play();
}

export function seek(sec: number) {
  if (get().recording) return;
  const { loop } = get();
  if (loop && (sec < loop[0] || sec >= loop[1])) setLoop(null);
  player.seek(Math.min(Math.max(0, sec), source.duration()));
  wake();
}

export function setLoop(loop: [number, number] | null) {
  set({ loop });
  player.setLoop(loop);
}

function setMix(solo: ReadonlySet<string>, mute: ReadonlySet<string>) {
  set({ solo, mute });
  player.setMix({ solo, mute });
}
const flipped = (from: ReadonlySet<string>, name: string) => {
  const to = new Set(from);
  if (!to.delete(name)) to.add(name);
  return to;
};
export function toggleSolo(track: string | null = get().track) {
  if (!track) return;
  setMix(flipped(get().solo, track), get().mute);
  say(`${trackName(track)} ${get().solo.has(track) ? "solo" : "solo off"}`);
}
export function toggleMute(track: string | null = get().track) {
  if (!track) return;
  setMix(get().solo, flipped(get().mute, track));
  say(`${trackName(track)} ${get().mute.has(track) ? "muted" : "on"}`);
}
export const toggleNth = (n: number) => toggleMute(get().frame?.tracks[n]?.name ?? null);

/** Everything back to the whole song. */
export function release() {
  setLoop(null);
  setMix(new Set(), get().mute);
  set({ marks: [], selected: null });
}

const SHORTEST = 0.25; // a drum hit in a loop of its own length would be a buzz

/** Jump there, loop it, and let only its own tracks be heard. */
export function audition(what: { start: number; end: number; tracks: string[]; id?: string | undefined; name: string }) {
  if (get().recording) return tell("The sound can be played when the recording is finished.");
  const start = Math.max(0, what.start), end = Math.min(source.duration(), Math.max(what.end, start + SHORTEST));
  if (end - start < 0.02) return;
  setMix(new Set(what.tracks), what.tracks.length ? new Set() : get().mute);
  setLoop([start, end]);
  set({ selected: what.id ?? null, ...(what.tracks[0] ? { track: what.tracks[0] } : {}) });
  stage.reveal(start, end);
  say(`Looping ${what.name}${what.tracks.length ? `, ${what.tracks.map(trackName).join(" and ")} only` : ""}`);
  void player.play(start);
}
export const auditionTarget = (t: Target) => audition({ start: t.start, end: t.end, tracks: t.tracks, id: t.id, name: t.title });
export const auditionHit = (h: Hit) => audition({ start: h.start_sec, end: h.end_sec, tracks: h.tracks, id: h.event_id ?? h.finding_id ?? undefined, name: h.title });

/** "Bar 17.3", or the time where there are no bars. */
export function placeOf(sec: number): string {
  const { frame } = get(), bar = frame && barBeat(frame.beats, sec, frame.meta.sample_rate);
  return bar ? `Bar ${bar}` : timecode(sec);
}
export const hintOf = (e: SoundEvent, track: string) => ({ title: title(e), detail: `${trackName(track)}, ${placeOf(e.start_sec)}, ${detail(e)}` });

/** The next or last event of the chosen track. */
export function step(by: 1 | -1) {
  const { track, selected } = get();
  if (!track) return;
  const list = source.events.of(track), now = selected ? list.findIndex((e) => e.id === selected.split("/")[0]) : -1;
  const at = player.position();
  const next = now >= 0 ? now + by : by > 0 ? list.findIndex((e) => e.start_sec >= at) : list.findLastIndex((e) => e.start_sec < at);
  const e = list[Math.min(list.length - 1, Math.max(0, next))];
  if (!e) return say(`${trackName(track)} has no events`);
  const hint = hintOf(e, track);
  set({ selected: e.id, hint });
  stage.reveal(e.start_sec, e.end_sec);
  say(`${hint.title}, ${hint.detail}`);
}
export function stepTrack(by: 1 | -1) {
  const { frame, track } = get();
  if (!frame) return;
  const n = Math.min(frame.tracks.length - 1, Math.max(0, frame.tracks.findIndex((t) => t.name === track) + by));
  set({ track: frame.tracks[n]!.name, selected: null });
  say(`${trackName(frame.tracks[n]!.name)}, ${source.events.of(frame.tracks[n]!.name).length} events`);
}
export function auditionSelected() {
  const { track, selected } = get(), there = selected ? source.events.find(selected.split("/")[0]!) : null;
  if (there) audition({ start: there.event.start_sec, end: there.event.end_sec, tracks: [there.track], id: there.event.id, name: title(there.event) });
  else if (track) toggleSolo(track);
}

// -- recording -------------------------------------------------------------------------------------------------

let asking = false;
export async function toggleListening() {
  const { recording, session } = get();
  if (asking) return;
  asking = true;
  try {
    if (recording) {
      await api.stop();
      return tell("Finishing: the last seconds are being heard again.");
    }
    if (!session?.simulated && !session?.microphone.allowed) return show("microphone");
    player.pause();
    const started = await api.listen();
    if (started.note) tell(started.note);
  } catch (e) {
    if (e instanceof ApiError && e.code === "microphone_off") show("microphone");
    else failed(e);
  } finally {
    asking = false;
  }
}

/** Command mode lasts for as long as D or the button is held. */
export function hold(down: boolean) {
  const s = get();
  if (down === s.held) return;
  if (!s.recording) return down ? tell("Voice commands need a running recording. Press L to start one.") : undefined;
  set({ held: down, ...(down ? { command: null } : {}) });
  say(down ? "Command mode" : "Command mode off");
  api.hold(down).catch((e: unknown) => {
    set({ held: false });
    failed(e);
  });
}

// -- the rest --------------------------------------------------------------------------------------------------

export const show = (panel: Panel | null) => set({ panel });
export function setKeys(on: boolean) {
  localStorage.setItem("keys", on ? "on" : "off");
  set({ keys: on });
}

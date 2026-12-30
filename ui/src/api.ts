/** What the server says, and how to ask it. The server is this program itself: nothing here leaves the computer. */

export type Status = "draft" | "refined" | "locked";

interface Placed {
  id: string;
  start_sample: number;
  end_sample: number;
  start_sec: number;
  end_sec: number;
  confidence: number;
  status: Status;
  source_pass: "A" | "B";
}
export interface Note extends Placed { type: "note"; midi_pitch: number; velocity: number }
export interface Chord extends Placed { type: "chord"; symbol: string; root: string; quality: string }
export interface DrumHit extends Placed { type: "drum_hit"; drum: string; velocity: number }
export interface Sfx extends Placed { type: "sfx"; tags: { label: string; confidence: number }[]; level_dbfs: number | null }
export interface Word { text: string; start_sec: number; end_sec: number; confidence: number }
export interface Speech extends Placed {
  type: "speech";
  text: string;
  voice_mode: string;
  is_final: boolean;
  transcribed_from: string;
  words: Word[];
}
export interface Unclassified extends Placed { type: "unclassified"; reason: string; level_dbfs: number | null }
export type SoundEvent = Note | Chord | DrumHit | Sfx | Speech | Unclassified;

export interface Section { id: string; group: string; label: string | null; start_sec: number; end_sec: number }
export interface TrackInfo {
  name: string;
  role: string;
  stem_method: string;
  /** null while a recording is running: its tracks are taken apart when it ends. */
  stem_audio_path: string | null;
  event_count: number;
  fx_profile: { integrated_lufs?: { value: number | null } } | null;
}
export interface Audit {
  named_tracks_pct: number;
  residual_pct: number;
  event_coverage_pct: number;
  per_track: { track: string; projection_pct: number; event_coverage_pct: number }[];
  null_test: { peak_error: number; tolerance: number; passed: boolean };
}
/** Everything about a project but its events. `beats` holds [sample, bar, beat]. */
export interface Frame {
  project_id: string;
  meta: {
    duration_sec: number;
    duration_samples: number;
    sample_rate: number;
    channels: number;
    bpm: number | null;
    time_signature: { numerator: number; denominator: number } | null;
    key: { tonic: string; mode: string } | null;
    integrated_lufs: number | null;
    true_peak_dbtp: number | null;
    revision_id: number;
    refinement_status: Status;
    locked_until_sample: number;
  };
  timeline_sections: Section[];
  tracks: TrackInfo[];
  residual_audit: Audit | null;
  beats: [number, number, number][];
}
export interface Finding {
  id: string;
  check: string;
  severity: "info" | "warning" | "error";
  tracks: string[];
  start_sec: number | null;
  end_sec: number | null;
  bar_start: number | null;
  bar_end: number | null;
  summary: string;
  suggestion: string | null;
}
export interface Critique { findings: Finding[] }
export interface Change {
  op: "add" | "update" | "supersede" | "remove" | "lock";
  path: string;
  target_id: string | null;
  before: Record<string, unknown> | null;
  after: Record<string, unknown> | null;
}
export interface Project { project_id: string; path: string; name: string; changed: number }
export interface Recording { project_id: string; device: string; max_minutes: number }
export interface Exporter { id: string; name: string; summary: string }
export interface Session {
  version: string;
  theme: { name: string; colors: Record<string, string> };
  microphone: { allowed: boolean; settings: string; problem: string | null };
  wake_phrase: string | null;
  simulated: string | null;
  recording: Recording | null;
  exporters: Exporter[];
}
export interface Hit {
  kind: string;
  title: string;
  detail: string;
  track: string | null;
  tracks: string[];
  start_sec: number;
  end_sec: number;
  bar: number | null;
  event_id: string | null;
  finding_id: string | null;
  content_trust: string | null;
}
export interface Found { query: string; understood: string; total: number; hits: Hit[] }
export interface Packet { max_tokens: number; estimated_tokens: number; text: string }
export interface OverviewView { estimated_tokens: number; text: string }
export interface Exported { folder: string; path: string; files: { name: string; bytes: number }[] }
export interface Loaded { frame: Frame; events: Record<string, SoundEvent[]>; critique: Critique | null }
export interface Command { accepted: boolean; action: string | null; by: string; reason: string | null; at_sec: number; text: string }

export type Message =
  | { type: "hello"; projects: Project[]; recording: Recording | null }
  | { type: "projects"; projects: Project[] }
  | { type: "watching"; project_id: string; revision: number }
  | { type: "revision"; revision_id: number; refinement_status: Status; changes: Change[] }
  | { type: "frame"; frame: Frame }
  | { type: "critique"; report: Critique }
  | { type: "replaced" | "gone" }
  | { type: "error"; error: string }
  | { type: "listen_started"; project_id: string; device: string; max_minutes: number; no_commands: string | null }
  | { type: "listen_finished"; project_id: string }
  | { type: "listen_failed"; error: string }
  | { type: "listen_note"; code: string; message: string }
  | { type: "analysis_progress"; stage: string; fraction: number }
  | { type: "audio_gap"; start_sec: number; lost_sec: number }
  | ({ type: "voice_command" } & Command);

export class ApiError extends Error {
  constructor(message: string, readonly code: string) {
    super(message);
  }
}

async function answer(r: Response): Promise<Response> {
  if (r.ok) return r;
  const said = (await r.json().catch(() => null)) as { error?: string; code?: string } | null;
  throw new ApiError(said?.error ?? `the server answered ${r.status}`, said?.code ?? "http");
}

async function get<T>(path: string, signal?: AbortSignal): Promise<T> {
  return (await answer(await fetch(path, signal ? { signal } : {}))).json() as Promise<T>;
}

async function post<T>(path: string, body: object = {}): Promise<T> {
  const headers = { "content-type": "application/json", "x-eardaw": "studio" };
  return (await answer(await fetch(path, { method: "POST", headers, body: JSON.stringify(body) }))).json() as Promise<T>;
}

const of = (project: string, rest: string) => `/api/projects/${encodeURIComponent(project)}/${rest}`;

export const soundUrl = (project: string, track: string) => of(project, `audio/${encodeURIComponent(track)}.wav`);
export const renderUrl = (project: string, path: string) => of(project, `renders/${path.split("/").map(encodeURIComponent).join("/")}`);

export const api = {
  session: () => get<Session>("/api/session"),
  projects: () => get<Project[]>("/api/projects"),
  scene: (p: string) => get<Loaded>(of(p, "scene")),
  packet: (p: string, tokens: number, signal?: AbortSignal) => get<Packet>(of(p, `packet?max_tokens=${tokens}`), signal),
  overview: (p: string, signal?: AbortSignal) => get<OverviewView>(of(p, "overview"), signal),
  search: (p: string, q: string, signal?: AbortSignal) => get<Found>(of(p, `search?q=${encodeURIComponent(q)}`), signal),
  export: (p: string, exporter: string, config: Record<string, string | number | boolean>) => post<Exported>(of(p, "export"), { exporter, config }),
  listen: () => post<Recording & { no_commands: string | null; note: string | null }>("/api/listen/start"),
  stop: () => post("/api/listen/stop"),
  hold: (down: boolean) => post("/api/listen/hold", { down }),
  async peaks(p: string, track: string, first = 0): Promise<Int16Array> {
    const data = await (await answer(await fetch(of(p, `peaks/${encodeURIComponent(track)}?first=${first}`)))).arrayBuffer();
    return new Int16Array(data);
  },
};

/** The live connection. It comes back by itself when the server does. */
export class Feed {
  private socket: WebSocket | null = null;
  private wanted: { project_id: string; revision: number } | null = null;
  private wait = 250;
  private patience = 8000;
  private timer = 0;
  private ended = false;

  constructor(private readonly hear: (m: Message) => void, private readonly state: (open: boolean) => void) {
    this.open();
  }

  private open() {
    const s = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/live`);
    this.socket = s;
    // On a bad line an attempt can hang for minutes, and a browser starts no second one to the same address meanwhile.
    const enough = window.setTimeout(() => s.close(), this.patience);
    s.onopen = () => {
      clearTimeout(enough);
      this.wait = 250;
      this.patience = 8000;
      this.state(true);
      this.ask();
    };
    s.onmessage = (e) => this.hear(JSON.parse(e.data as string) as Message);
    s.onclose = () => {
      clearTimeout(enough);
      if (this.ended) return;
      this.patience = Math.min(30000, this.patience * 2);
      this.state(false);
      this.timer = window.setTimeout(() => this.open(), this.wait);
      this.wait = Math.min(4000, this.wait * 2);
    };
  }

  private ask() {
    if (this.wanted && this.socket?.readyState === WebSocket.OPEN) this.socket.send(JSON.stringify({ type: "watch", ...this.wanted }));
  }

  watch(project_id: string, revision: number) {
    this.wanted = { project_id, revision };
    this.ask();
  }

  /** Where to go on after the connection was lost. */
  at(revision: number) {
    if (this.wanted) this.wanted.revision = revision;
  }

  close() {
    this.ended = true;
    clearTimeout(this.timer);
    this.socket?.close();
  }
}

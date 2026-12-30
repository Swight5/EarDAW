import { useSyncExternalStore } from "react";
import type { Command, Critique, Frame, Hit, Project, Recording, Session } from "./api";

export interface Toast { id: number; kind: "info" | "problem"; text: string }
export type Panel = "search" | "export" | "help" | "microphone";

export interface State {
  phase: "starting" | "empty" | "loading" | "ready" | "failed";
  problem: string;
  /** The connection for live updates: "late" has never worked so far, "lost" did. */
  live: "starting" | "open" | "late" | "lost";
  session: Session | null;
  projects: Project[];
  projectId: string | null;
  frame: Frame | null;
  report: Critique | null;
  /** Goes up whenever the events have changed. They are kept outside, because there can be many thousands. */
  version: number;
  revision: number;
  playing: boolean;
  loop: [number, number] | null;
  solo: ReadonlySet<string>;
  mute: ReadonlySet<string>;
  track: string | null;
  selected: string | null;
  marks: Hit[];
  recording: Recording | null;
  progress: { stage: string; fraction: number } | null;
  held: boolean;
  command: Command | null;
  toasts: Toast[];
  panel: Panel | null;
  keys: boolean;
  /** What is under the pointer or the keyboard. */
  hint: { title: string; detail: string } | null;
  spoken: string;
}

let state: State = {
  phase: "starting", problem: "", live: "starting", session: null, projects: [], projectId: null, frame: null, report: null, version: 0, revision: 0,
  playing: false, loop: null, solo: new Set(), mute: new Set(), track: null, selected: null, marks: [], recording: null, progress: null, held: false,
  command: null, toasts: [], panel: null, keys: localStorage.getItem("keys") !== "off", hint: null, spoken: "",
};
const listeners = new Set<() => void>();

export const get = () => state;
export function set(change: Partial<State>) {
  state = { ...state, ...change };
  listeners.forEach((l) => l());
}
export function subscribe(l: () => void) {
  listeners.add(l);
  return () => void listeners.delete(l);
}
export const use = <T,>(pick: (s: State) => T): T => useSyncExternalStore(subscribe, () => pick(state));

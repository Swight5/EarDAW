/** The events of a project, kept up to date from the revisions that the server sends. */

import type { Change, SoundEvent } from "./api";

/** An event that took the place of others: where it came from, for the animation. */
export interface Move {
  event: SoundEvent;
  track: string;
  from: SoundEvent | null;
}
export interface News {
  moves: Move[];
  gone: { event: SoundEvent; track: string }[];
  locked: number;
}

export class Events {
  private readonly byId = new Map<string, { event: SoundEvent; track: string }>();
  private readonly byTrack = new Map<string, SoundEvent[]>();
  private readonly unsorted = new Set<string>();

  constructor(events: Record<string, SoundEvent[]> = {}) {
    for (const [track, list] of Object.entries(events)) for (const event of list) this.add(track, event);
  }

  get size() {
    return this.byId.size;
  }

  find(id: string) {
    return this.byId.get(id);
  }

  /** The events of a track, by their start. */
  of(track: string): readonly SoundEvent[] {
    const list = this.byTrack.get(track) ?? [];
    if (this.unsorted.delete(track)) list.sort((a, b) => a.start_sample - b.start_sample || a.end_sample - b.end_sample);
    return list;
  }

  private add(track: string, event: SoundEvent) {
    this.byId.set(event.id, { event, track });
    let list = this.byTrack.get(track);
    if (!list) this.byTrack.set(track, (list = []));
    const last = list[list.length - 1];
    if (last && last.start_sample > event.start_sample) this.unsorted.add(track);
    list.push(event);
  }

  private remove(id: string) {
    const there = this.byId.get(id);
    if (!there) return undefined;
    this.byId.delete(id);
    const list = this.byTrack.get(there.track)!;
    list.splice(list.indexOf(there.event), 1);
    return there;
  }

  /** One revision. The same rules as `replay` in project/revisions.py. */
  apply(changes: readonly Change[]): News {
    const added: Move[] = [];
    const gone: News["gone"] = [];
    const cameFrom = new Map<string, SoundEvent>();
    let locked = 0;
    for (const c of changes) {
      if (c.op === "lock") {
        for (const id of (c.after?.events as string[] | undefined) ?? []) {
          const there = this.byId.get(id);
          if (there && there.event.status !== "locked") {
            there.event.status = "locked";
            locked++;
          }
        }
        continue;
      }
      if (!c.path.endsWith("/events") || !c.target_id) continue;
      if (c.op === "add") {
        const { track, ...event } = c.after as unknown as SoundEvent & { track: string };
        if (this.byId.has(event.id)) continue; // heard twice after the connection was lost
        this.add(track, event);
        added.push({ event: event, track, from: null });
      } else if (c.op === "update") {
        const there = this.byId.get(c.target_id);
        if (!there) continue;
        Object.assign(there.event, c.after);
        this.unsorted.add(there.track);
      } else {
        const was = this.remove(c.target_id);
        if (!was) continue;
        gone.push(was);
        for (const id of (c.after?.superseded_by as string[] | undefined) ?? []) {
          // of several drafts, the one that is closest
          const now = this.byId.get(id)?.event ?? added.find((m) => m.event.id === id)?.event;
          const other = cameFrom.get(id);
          if (!now || !other || distance(was.event, now) < distance(other, now)) cameFrom.set(id, was.event);
        }
      }
    }
    for (const m of added) {
      const from = cameFrom.get(m.event.id);
      if (from?.type === m.event.type) m.from = from;
    }
    return { moves: added, gone, locked };
  }
}

const distance = (a: SoundEvent, b: SoundEvent) => Math.abs(a.start_sec - b.start_sec) + Math.abs(a.end_sec - b.end_sec) + (a.type === b.type ? 0 : 1e6);

/** The first index whose start is not before `sec`. `list` is sorted by start. */
export function firstAt(list: readonly { start_sec: number }[], sec: number): number {
  let lo = 0, hi = list.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (list[mid]!.start_sec < sec) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

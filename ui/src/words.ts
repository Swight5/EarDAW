/** How things are called on the page. */

import type { SoundEvent } from "./api";
import { pitchName } from "./time";

const TRACKS: Record<string, string> = {
  drums: "Drums", bass: "Bass", chords_harmony: "Chords", melody_lead: "Lead", vocals: "Voice", sfx_foley: "Effects", residual: "Residual",
};
export const trackName = (name: string) => TRACKS[name] ?? name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

const DRUMS: Record<string, string> = { hihat: "Hi-hat", hihat_open: "Open hat", hihat_closed: "Hi-hat" };
export const drumName = (name: string) => DRUMS[name] ?? name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

const CHECKS: Record<string, string> = { masking: "Masking", clipping: "Clipping", true_peak: "True peak", hum: "Hum", phase: "Phase", tempo_drift: "Tempo drift", buried_vocals: "Buried voice" };
export const checkName = (name: string) => CHECKS[name] ?? name.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());

export const firstTag = (label: string) => label.split(",")[0]!.trim();

export function title(e: SoundEvent): string {
  switch (e.type) {
    case "note": return pitchName(e.midi_pitch);
    case "chord": return e.symbol;
    case "drum_hit": return drumName(e.drum);
    case "sfx": return e.tags[0] ? firstTag(e.tags[0].label) : "Sound";
    case "speech": return `“${e.text}”`;
    case "unclassified": return "Unexplained sound";
  }
}

export function detail(e: SoundEvent): string {
  const facts = [`${(e.end_sec - e.start_sec).toFixed(2)} s`];
  if ("velocity" in e) facts.push(`velocity ${e.velocity}`);
  if ("level_dbfs" in e && e.level_dbfs !== null) facts.push(`${e.level_dbfs.toFixed(1)} dBFS`);
  if (e.type === "unclassified") facts.push("nothing could name it");
  else facts.push(`${Math.round(e.confidence * 100)}% sure`);
  facts.push(e.status === "locked" ? "locked" : e.source_pass === "A" ? "first guess" : "refined");
  return facts.join(", ");
}

export const number = (n: number) => n.toLocaleString("en-US");
export const size = (bytes: number) => (bytes < 1000 ? `${bytes} B` : bytes < 1e6 ? `${(bytes / 1e3).toFixed(0)} kB` : `${(bytes / 1e6).toFixed(1)} MB`);

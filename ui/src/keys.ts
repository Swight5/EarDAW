import { useEffect } from "react";
import { get } from "./store";
import { hold, release, show, toggle, toggleListening, toggleMute, toggleNth, toggleSolo } from "./studio";

export const KEYS: [keys: string, does: string][] = [
  ["Space", "Play or pause"],
  ["L", "Start or stop recording"],
  ["D, held", "Command mode: what you say is a command"],
  ["S", "Solo the chosen track"],
  ["M", "Mute the chosen track"],
  ["1 to 7", "Turn a track off or on"],
  ["⌘K or Ctrl K", "Search the sound"],
  ["Esc", "Back to the whole song"],
  ["?", "This list"],
  ["← →", "On the timeline: last or next event"],
  ["↑ ↓", "On the timeline: choose a track"],
  ["Enter", "On the timeline: loop the event alone"],
  ["+ − 0", "On the timeline: closer, further, everything"],
];

const typing = (t: EventTarget | null) => t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));

export function useKeys() {
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        return show(get().panel === "search" ? null : "search");
      }
      if (get().panel || e.metaKey || e.ctrlKey || e.altKey || typing(e.target)) return;
      if (e.key === "Escape") return release();
      if (!get().keys) return; // single keys can be turned off: they get in the way of voice control
      const key = e.key.toLowerCase();
      if (key === " ") {
        if (e.target instanceof HTMLButtonElement && e.target.matches(":focus-visible")) return; // the key belongs to the button
        e.preventDefault();
        if (!e.repeat) toggle();
      } else if (e.repeat) return;
      else if (key === "l") void toggleListening();
      else if (key === "d") hold(true);
      else if (key === "s") toggleSolo();
      else if (key === "m") toggleMute();
      else if (key === "?") show("help");
      else if (/^[1-7]$/.test(key)) toggleNth(Number(key) - 1);
    };
    const up = (e: KeyboardEvent) => e.key.toLowerCase() === "d" && hold(false);
    const away = () => hold(false); // a key that is let go in another window is never heard here
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    window.addEventListener("blur", away);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
      window.removeEventListener("blur", away);
    };
  }, []);
}

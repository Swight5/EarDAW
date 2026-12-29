/** Colors come from the theme plugin at run time: the style sheet and the canvases only know their names. */

export type Colors = Record<string, string>;
export const colors: Colors = {};

const cache = new Map<string, string>();

export function applyTheme(theme: Colors) {
  Object.assign(colors, theme);
  cache.clear();
  for (const [name, value] of Object.entries(theme)) document.documentElement.style.setProperty(`--${name.replaceAll("_", "-")}`, value);
}

/** A track's color by its role; what has no role of its own looks like the residual. */
export const colorOf = (role: string) => colors[role] ?? colors["residual"] ?? "#888888";

/** The color, that much of it. For the canvases, which cannot do color-mix. */
export function alpha(color: string, a: number): string {
  const key = `${color}${a}`;
  let made = cache.get(key);
  if (!made) cache.set(key, (made = `${color}${Math.round(a * 255).toString(16).padStart(2, "0")}`));
  return made;
}

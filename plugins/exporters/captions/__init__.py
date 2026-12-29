"""What was said and sung as subtitles, with the time of every word."""

import re

from stemsight.plugins import ExporterPlugin, PluginError
from stemsight.schema import SpeechEvent
from stemsight.views.untrusted import plain

LINE = 42  # letters; two lines at most, as is usual for subtitles
LONGEST_SEC = 6.0
PAUSE_SEC = 1.2
SHORTEST_SEC = 0.05


def stamp(ms, mark):
    return f"{ms // 3_600_000:02d}:{ms // 60_000 % 60:02d}:{ms // 1000 % 60:02d}{mark}{ms % 1000:03d}"


def lines(words):
    """How the words fall on lines, as lists of them, or None if they need more than two."""
    out = [[]]
    for w in words:
        if out[-1] and len(" ".join(x["text"] for x in [*out[-1], w])) > LINE:
            out.append([])
        out[-1].append(w)
    return out if len(out) <= 2 else None


def cues(words):
    """Words in groups that can be read at once. Breaks after sentences and pauses where there are any."""
    out = []
    for w in words:
        now = out[-1] if out else None
        full = now and (
            lines([*now, w]) is None or (w["end"] - now[0]["start"]) / 1000 > LONGEST_SEC or (w["start"] - now[-1]["end"]) / 1000 > PAUSE_SEC
            or re.search(r"[.!?…]$", now[-1]["text"]) or w["line"] != now[-1]["line"]
        )  # fmt: skip
        if not now or full:
            out.append([w])
        else:
            now.append(w)
    return out


class Captions(ExporterPlugin):
    id = "captions"
    version = "1.0.0"
    license = "MIT"
    format_name = "Captions (SRT and VTT)"

    def export(self, project, dest, ctx):
        spoken = [e for t in project.scene.tracks for e in t.events if isinstance(e, SpeechEvent) and e.is_final and e.status != "draft"]
        words = sorted(
            ({"text": text, "start": round(w.start_sec * 1000), "end": round(w.end_sec * 1000), "line": e.id} for e in spoken for w in e.words if (text := plain(w.text, 80))),
            key=lambda w: w["start"],
        )
        if not words:
            raise PluginError("this project has no finished words to write captions from")
        for a, b in zip(words, [*words[1:], None], strict=True):  # every word gets a time of its own, without overlaps
            a["end"] = max(a["end"], a["start"] + round(SHORTEST_SEC * 1000))
            if b:
                b["start"] = max(b["start"], a["start"] + 1)
                a["end"] = min(a["end"], b["start"])
        groups = cues(words)

        def srt(groups):
            out = []
            for i, g in enumerate(groups, 1):
                text = "\n".join(" ".join(w["text"] for w in line) for line in lines(g) or [g])
                text = text.replace("{", "(").replace("}", ")")  # some players take {\an8} for a command; `plain` already took out < and >
                out.append(f"{i}\n{stamp(g[0]['start'], ',')} --> {stamp(g[-1]['end'], ',')}\n{text}\n")
            return "\n".join(out)

        def vtt(groups):
            out = ["WEBVTT\n"]
            for g in groups:
                text = "\n".join(" ".join((f"<{stamp(w['start'], '.')}>" if w is not g[0] else "") + escaped(w) for w in line) for line in lines(g) or [g])
                out.append(f"{stamp(g[0]['start'], '.')} --> {stamp(g[-1]['end'], '.')}\n{text}\n")
            return "\n".join(out)

        def escaped(w):
            return w["text"].replace("&", "&amp;").replace("‹", "&lt;").replace("›", "&gt;")

        dest.mkdir(parents=True, exist_ok=True)
        made = {"captions.srt": srt(groups), "captions.vtt": vtt(groups), "words.srt": srt([[w] for w in words])}
        for name, text in made.items():
            (dest / name).write_text(text, "utf-8")
        return [dest / name for name in made]

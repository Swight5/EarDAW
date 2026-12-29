"""How a later, better look at the same sound replaces an earlier one. Plain functions on events, without any audio models.

Pass A's drafts meet Pass B in `judge_drafts`. Overlapping windows of Pass B meet each other in `continue_events`: up to the
cut the earlier window counts, after it the later one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter1d

from stemsight.engine.speech import NEW_EVENT_SEC
from stemsight.schema import ChordEvent, DrumEvent, Event, NoteEvent, SfxEvent, SpeechEvent, Word

NEAR_SEC = 0.05
LASTING = ("chord", "sfx", "speech", "unclassified")  # these describe a stretch, so a quick guess at their start may be far off
WORTH_SEC = 0.25  # shorter remains of something that began before the cut are not worth an event
Placed = tuple[str, Event]  # track, event


def _overlap(a: Event, b: Event) -> float:
    return min(a.end_sec, b.end_sec) - max(a.start_sec, b.start_sec)


def _near(a: Event, b: Event) -> bool:
    return abs(a.start_sec - b.start_sec) <= NEAR_SEC + 1e-9


def _spoken_then(e: Event, t: float) -> bool:
    """Whether a word was being said at that moment. Measured: its consonants look like drum hits to Pass A."""
    return isinstance(e, SpeechEvent) and any(w.start_sec - NEAR_SEC <= t <= w.end_sec for w in e.words)


# -- Pass A against Pass B ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Verdict:
    track: str
    event: Event  # as it goes on, if it survives
    survives: bool
    reason: str
    by: list[str] = field(default_factory=list)  # the events that took its place


def _replaces(new: Event, draft: Event) -> bool:
    if new.type != draft.type:
        return False
    if isinstance(new, NoteEvent) and isinstance(draft, NoteEvent) and new.midi_pitch != draft.midi_pitch:  # more than 50 cents apart
        return False
    if _near(new, draft):
        return True
    shorter = min(new.end_sec - new.start_sec, draft.end_sec - draft.start_sec)
    return draft.type in LASTING and _overlap(new, draft) >= 0.5 * shorter > 0


def judge_drafts(drafts: Sequence[Placed], refined: Sequence[Event], onsets: Sequence[float], transcribed: bool) -> list[Verdict]:
    """What becomes of each draft once Pass B has heard the same stretch.

    `onsets` are the seconds at which the audio has an attack. `transcribed` says whether Pass B could have written words down.
    """
    out = []
    for track, d in drafts:
        by = [r.id for r in refined if _replaces(r, d)]
        if by:
            out.append(Verdict(track, d, False, "replaced_by_pass_b", by))
            continue
        half = d.model_copy(update={"confidence": d.confidence / 2, "status": "refined"})
        if isinstance(d, SpeechEvent):  # an onset is no evidence for words, and an invented word is worse than a missing one
            out.append(Verdict(track, d, False, "words_not_confirmed") if transcribed else Verdict(track, half, True, "kept_from_pass_a"))
            continue
        others = [r.id for r in refined if r.type != "chord" and (_near(r, d) or _spoken_then(r, d.start_sec))]
        if others:
            out.append(Verdict(track, d, False, "explained_by_another_event", others))
        elif any(abs(t - d.start_sec) <= NEAR_SEC for t in onsets):
            out.append(Verdict(track, half, True, "kept_from_pass_a"))
        else:
            out.append(Verdict(track, d, False, "no_onset_there"))
    return out


# -- one window of Pass B after the other --------------------------------------------------------------


@dataclass
class Joined:
    after: dict[str, Placed] = field(default_factory=dict)
    why: dict[str, str] = field(default_factory=dict)  # for every event that changed or went
    ids: dict[str, str] = field(default_factory=dict)  # id in the new window -> id it lives on under
    retold: set[str] = field(default_factory=set)  # sentences with new words, whose delivery has to be measured again


def _what(e: Event) -> tuple[object, ...]:
    """Two events can only be the same one if this agrees."""
    if isinstance(e, NoteEvent):
        return e.type, e.midi_pitch
    if isinstance(e, DrumEvent):
        return e.type, e.drum
    if isinstance(e, ChordEvent):
        return e.type, e.symbol
    if isinstance(e, SfxEvent):
        return e.type, e.tags[0].label
    return (e.type,)


def _span(first: int, last: int, sr: int) -> dict[str, float]:
    return {"start_sample": first, "end_sample": last, "start_sec": first / sr, "end_sec": last / sr}


def continue_events(before: Sequence[Placed], fresh: Sequence[Placed], cut: int, sr: int) -> Joined:
    """Join the events of the next window to those before it. Locked events stay exactly as they are."""
    out, at = Joined(), cut / sr
    settled = [(t, e) for t, e in before if e.start_sample < cut and not isinstance(e, SpeechEvent)]
    open_ones = [(t, e) for t, e in before if e.start_sample >= cut and not isinstance(e, SpeechEvent)]
    out.after = {e.id: (t, e) for t, e in settled}

    def grow(track: str, old: Event, end: int) -> None:
        if old.status != "locked" and end != old.end_sample:
            out.after[old.id] = (track, old.model_copy(update=_span(old.start_sample, end, sr)))
            out.why[old.id] = "continues"

    new_chords = []
    for track, f in sorted(((t, e) for t, e in fresh if not isinstance(e, SpeechEvent)), key=lambda x: x[1].start_sample):
        covers = f.start_sample < cut < f.end_sample
        same = [(t, e) for t, e in settled if _what(e) == _what(f)]
        twin = next(((t, e) for t, e in same if _near(e, f)), None)
        if twin is None and covers:
            twin = next(((t, e) for t, e in same if e.status != "locked" and e.end_sample >= cut), None)
        if twin and (f.start_sec < at + NEAR_SEC):
            out.ids[f.id] = twin[1].id
            if f.end_sample > cut:
                grow(*twin, f.end_sample)
            continue
        if f.start_sec < at - NEAR_SEC:
            if not (covers and f.type in LASTING and f.end_sec - at >= WORTH_SEC):
                continue  # the earlier window has already decided about this stretch
            f = f.model_copy(update=_span(cut, f.end_sample, sr))
        again = min(((t, e) for t, e in open_ones if _what(e) == _what(f) and _near(e, f)), key=lambda x: abs(x[1].start_sample - f.start_sample), default=None)
        if again:
            open_ones.remove(again)
            old = again[1]
            out.ids[f.id] = old.id
            out.after[old.id] = (track, f.model_copy(update={"id": old.id, "supersedes": old.supersedes}))
            out.why[old.id] = "heard_again_with_more_context"
        else:
            out.ids[f.id] = f.id
            out.after[f.id] = (track, f)
        if isinstance(f, ChordEvent):
            new_chords.append(f)
    for _, e in open_ones:
        out.why[e.id] = "not_heard_with_more_context"
    if new_chords:  # only one chord sounds at a time
        for track, e in settled:
            now = out.after[e.id][1]
            if isinstance(e, ChordEvent) and now.end_sample > new_chords[0].start_sample:
                grow(track, e, max(e.start_sample, new_chords[0].start_sample))
    _continue_speech(before, fresh, cut, sr, out)
    return out


def _middle(w: Word) -> float:
    return (w.start_sample + w.end_sample) / 2


def _with_words(e: SpeechEvent, words: Sequence[Word], sr: int) -> SpeechEvent:
    span = _span(words[0].start_sample, words[-1].end_sample, sr)
    return e.model_copy(update={**span, "words": list(words), "text": " ".join(w.text for w in words)})


def _continue_speech(before: Sequence[Placed], fresh: Sequence[Placed], cut: int, sr: int, out: Joined) -> None:
    last: tuple[str, SpeechEvent] | None = None
    kept: list[Word] = []
    open_ones: list[Placed] = []
    for track, e in sorted((x for x in before if isinstance(x[1], SpeechEvent)), key=lambda x: x[1].start_sample):
        assert isinstance(e, SpeechEvent)
        words = [w for w in e.words if _middle(w) < cut]
        if e.status == "locked" or (not e.words and e.start_sample < cut):
            out.after[e.id] = (track, e)
            words = e.words
        elif words:
            changed = len(words) < len(e.words)
            e = _with_words(e, words, sr) if changed else e
            out.after[e.id] = (track, e)
            if changed:
                out.why[e.id] = "not_heard_with_more_context"
                out.retold.add(e.id)
        else:
            open_ones.append((track, e))
            continue
        last, kept = (track, e), list(words)
    end = max((w.end_sample for w in kept), default=0)
    for track, f in sorted((x for x in fresh if isinstance(x[1], SpeechEvent)), key=lambda x: x[1].start_sample):
        assert isinstance(f, SpeechEvent)
        if not f.words:
            if f.start_sample < cut:
                continue
            take = f
        else:
            words = [w for w in f.words if _middle(w) >= max(end, cut - 0.3 * sr) and not any(_same_word(w, k) for k in kept)]
            if not words:
                if last:
                    out.ids[f.id] = last[1].id
                continue
            if last and last[1].status != "locked" and last[1].words and f.start_sample < cut and words[0].start_sample - end < NEW_EVENT_SEC * sr:
                joined = _with_words(last[1], [*last[1].words, *words], sr)
                out.after[joined.id] = (last[0], joined)
                out.why[joined.id] = "continues"
                out.retold.add(joined.id)
                out.ids[f.id] = joined.id
                last, end = (last[0], joined), words[-1].end_sample
                continue
            take = f
            if len(words) < len(f.words):
                take = _with_words(f, words, sr)
                out.retold.add(f.id)
        again = next(((t, e) for t, e in open_ones if _overlap(e, take) > 0), None)
        if again:
            open_ones.remove(again)
            old = again[1]
            take = take.model_copy(update={"id": old.id, "supersedes": old.supersedes})
            out.why[old.id] = "heard_again_with_more_context"
            if f.id in out.retold:
                out.retold.remove(f.id)
                out.retold.add(old.id)
        out.ids[f.id] = take.id
        out.after[take.id] = (track, take)
    for _, e in open_ones:
        out.why[e.id] = "not_heard_with_more_context"


def _same_word(a: Word, b: Word) -> bool:
    shared = min(a.end_sample, b.end_sample) - max(a.start_sample, b.start_sample)
    return shared > 0.3 * min(a.end_sample - a.start_sample, b.end_sample - b.start_sample)


def quiet_cut(x: np.ndarray, first: int, last: int, sr: int) -> int:
    """The quietest moment of (channels, frames) audio between two samples, where a seam disturbs least. In even sound, the middle."""
    hop = max(1, sr // 100)
    power = np.mean(x[:, first:last].astype(np.float64) ** 2, axis=0)
    n = len(power) // hop
    if n < 3:
        return (first + last) // 2
    level = 10 * np.log10(uniform_filter1d(power[: n * hop].reshape(n, hop).mean(1), 5, mode="nearest") + 1e-9)
    away = np.abs(np.arange(n) / (n - 1) - 0.5) * 2
    return first + int(np.argmin(level + 3 * away)) * hop + hop // 2

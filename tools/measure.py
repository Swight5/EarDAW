"""Measures how accurate and how fast StemSight is. The tables in docs/MEASUREMENTS.md come from here.

    uv run python tools/measure.py PART...        parts: beats drums rooms songs planted demo speech passes live real

All parts but `real` use sound that is made here, so the right answer is known. `real` downloads three Creative Commons
songs, 5 MB in all, through librosa. Parts that use `deep` need its models: run `stemsight analyze` with `--quality deep` once.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1]))
from tests.synth.audio import CHORDS, SR, click_track, drum_pattern, effect, place, random_kit, song
from tests.synth.score import f1, macro_f1

MODES = ("fast", "deep")
WORKERS = 4
STORY = """Every morning the baker opens the shop before the street lights go out. She weighs the flour, warms the milk and
listens to the radio while the first loaves rise. By then a short line has formed outside. A teacher buys two rolls, a nurse
asks for rye bread, and a small boy counts his coins very carefully. Nobody is in a hurry today, because the river has
flooded the lower road and the buses are late. Someone tells a story about a lost umbrella that went to another city and came
back by post. The baker laughs, wipes the counter and writes a note for her brother, who will take over at noon. When the
rain finally stops, sunlight falls through the window and the whole room smells of cinnamon and coffee. Tomorrow she plans to
try a new recipe with walnuts, honey and a little salt. If it works, she will name it after the river."""


def table(*rows: tuple[object, ...]) -> None:
    head, *body = rows
    print("\n| " + " | ".join(map(str, head)) + " |\n|" + "---|" * len(head))
    for row in body:
        print("| " + " | ".join(map(str, row)) + " |", flush=True)
    print(flush=True)


def _beats(bpm: int) -> tuple[float, float]:
    from stemsight.dsp.rhythm import build_grid, track_beats_dsp

    x, truth = click_track(bpm, 14)
    track = track_beats_dsp(x, SR)
    assert track, bpm
    inner = [b for b in track.beats if truth[0] - 0.02 <= b <= truth[-1] + 0.02]
    return abs(build_grid(track, len(x), SR).bpm / bpm - 1), max(float(np.min(np.abs(truth - b))) for b in inner)


def beats() -> None:
    """Clicks from 60 to 180 BPM."""
    tempos = range(60, 181, 5)
    with ProcessPoolExecutor(WORKERS) as pool:
        tempo, place_ = np.array(list(pool.map(_beats, tempos))).T
    table(("Clicks", "Largest tempo error", "Largest beat error"), (f"{len(tempos)} tempos, 60 to 180 BPM", f"{tempo.max():.2%}", f"{1000 * place_.max():.0f} ms"))


def _kit(seed: int) -> tuple[float, dict[str, float]]:
    from stemsight.dsp.drums import classify_drums

    x, truth = drum_pattern(random_kit(seed), 80 + 7 * (seed % 11), 4, seed=seed)
    got = [(h.time, h.drum) for h in classify_drums(x, SR)]
    return macro_f1(got, truth, 0.03), {d: f1([e for e in got if e[1] == d], [t for t in truth if t[1] == d], 0.03) for _, d in truth}


def drums() -> None:
    """Kits that no rule was made for."""
    with ProcessPoolExecutor(WORKERS) as pool:
        found = list(pool.map(_kit, range(200, 260)))
    macro = [m for m, _ in found]
    names = ("kick", "snare", "hihat", "tom", "cymbal")
    table(
        ("Drum kits", "Mean F1", "Worst kit", *names),
        (len(found), f"{np.mean(macro):.2f}", f"{min(macro):.2f}", *(f"{np.mean([f[n] for _, f in found if n in f]):.2f}" for n in names)),
    )


def _room(job: tuple[float, int, int | None]) -> float | None:
    from stemsight.dsp.fx import rt60
    from tests.unit.test_fx import hits_in_a_room

    seconds, seed, noise_db = job
    x = hits_in_a_room(seconds, seed)
    if noise_db is not None:
        x = x + 10 ** (noise_db / 20) * np.random.default_rng(seed + 50).standard_normal(len(x))
    value = rt60(x, SR).value
    return None if value is None else abs(value / seconds - 1)


def rooms() -> None:
    """Hits in rooms with an exact reverberation time."""
    rows: list[tuple[object, ...]] = [("Background noise", "Rooms, 0.3 to 2.0 s", "Median error", "Largest error", "Not measurable")]
    with ProcessPoolExecutor(WORKERS) as pool:
        for noise in (None, -55, -45):
            got = list(pool.map(_room, [(rt, s, noise) for rt in (0.3, 0.5, 0.8, 1.2, 2.0) for s in range(8)]))
            known = [v for v in got if v is not None]
            rows.append((f"{noise} dBFS" if noise else "none", len(got), f"{np.median(known):.1%}", f"{max(known):.1%}", got.count(None)))
    table(*rows)


def _analyze(x: np.ndarray, quality: str, speech: bool = False):
    from stemsight.engine.offline import Options, analyze_audio
    from stemsight.plugins.registry import discover

    a = analyze_audio(x, SR, Options(speech=speech, quality=quality), discover(entry_points=False, user_dir=None))  # type: ignore[arg-type]
    assert a.scene.residual_audit.null_test.passed
    if warned := [d.code for d in a.scene.diagnostics if d.code.startswith("SEPARATOR")]:
        print(f"note: {quality} did not run as asked: {warned}")
    return a


def songs() -> None:
    """Notes, chords and drums of whole songs."""
    basses = {"Em": 40, "G": 31, "D": 38, "A": 33}
    rows: list[tuple[object, ...]] = [("Mode", "Tempo", "Chords right", "Bass notes F1", "Chord notes F1", "Kick F1", "Snare F1", "Hi-hat F1")]
    for quality in MODES:
        for bpm in (92, 120, 150):
            s, beat = song(bpm, sfx_at=None), 60 / bpm
            a = _analyze(s.audio, quality)
            events = [(t.name, e) for t in a.scene.tracks for e in t.events]
            chords = [e for _, e in events if e.type == "chord"]
            t = np.arange(0.05, s.chords[-1][1] - 0.05, 0.05)
            right = [next((n for c, d, n in s.chords if c <= u < d), "") == next((c.symbol for c in chords if c.start_sec <= u < c.end_sec), "N") for u in t]
            notes = {name: [(e.start_sec, e.midi_pitch) for lane, e in events if e.type == "note" and lane in lanes]
                     for name, lanes in {"bass": ("bass",), "chords": ("chords_harmony", "melody_lead")}.items()}  # fmt: skip
            hits = [(e.start_sec, e.drum) for _, e in events if e.type == "drum_hit"]
            rows.append((
                quality, f"{bpm} BPM, found {a.scene.meta.bpm:.1f}", f"{np.mean(right):.0%}",
                f"{f1(notes['bass'], [(c + i * beat, basses[n]) for c, _, n in s.chords for i in range(4)]):.2f}",
                f"{f1(notes['chords'], [(c + i * beat, p) for c, _, n in s.chords for i in range(4) for p in CHORDS[n]]):.2f}",
                *(f"{f1([h for h in hits if h[1] == d], [h for h in s.drums if h[1] == d]):.2f}" for d in ("kick", "snare", "hihat")),
            ))  # fmt: skip
    table(*rows)


def planted() -> None:
    """One sound that no instrument makes, at 6.8 s in a 16 s song."""
    rows: list[tuple[object, ...]] = [("Mode", "Planted sound", "Reported", "Off by", "Other unexplained sounds", "Residual", "Explained")]
    for quality in MODES:
        for name in ("burst", "laser", "boom", "crackle"):
            s = song(120, sfx_at=None)
            extra = np.zeros(s.audio.shape[1])
            place(extra, effect(name), 6.8)
            a = _analyze((s.audio + 0.6 * extra).astype(np.float32), quality)
            heard = [(t.name, e) for t in a.scene.tracks for e in t.events if e.type in ("sfx", "unclassified")]
            near = [(lane, e) for lane, e in heard if abs(e.start_sec - 6.8) <= 0.05]
            audit = a.scene.residual_audit
            what = near and (near[0][1].tags[0].label if near[0][1].type == "sfx" else "unclassified")
            rows.append((
                quality, name, f"{what}, in `{near[0][0]}`" if near else "**missed**", f"{1000 * min(abs(e.start_sec - 6.8) for _, e in near):.0f} ms" if near else "",
                len(heard) - len(near), f"{audit.residual_pct:.2f}%", f"{audit.event_coverage_pct:.1f}%",
            ))  # fmt: skip
    table(*rows)


def _demo(quality: str) -> tuple[object, ...]:
    from stemsight.audit.critique import critique
    from stemsight.demo import build

    warnings.simplefilter("ignore")
    played = build()
    heard = _analyze(played.mix, quality, speech=True)

    def events(a: Any, *types: str) -> list[Any]:
        return [e for t in a.scene.tracks for e in t.events if e.type in types]

    def chords(a: Any) -> list[str]:
        middles = [(bar + 0.5) * 4 * 60 / 104 for bar in range(24)]
        return [next((c.symbol for c in events(a, "chord") if c.start_sec <= m < c.end_sec), "") for m in middles]

    def score(d: str) -> str:
        h, p = ([(e.start_sec, d) for e in events(a, "drum_hit") if e.drum.startswith(d)] for a in (heard, played))
        return f"{f1(h, p):.2f}"

    bass = [[(e.start_sec, e.midi_pitch) for t in a.scene.tracks if t.name == "bass" for e in t.events if e.type == "note"] for a in (heard, played)]
    extra, reported = events(played, "sfx", "unclassified"), events(heard, "sfx", "unclassified")
    found = [e for e in extra if any(abs(e.start_sec - r.start_sec) <= 0.05 for r in reported)]
    faults = [f"{f.check}, from {f.start_sec:.1f} to {f.end_sec:.1f} s" for f in critique(heard.scene, heard.mix, heard.audio).findings]
    words = [" ".join(e.text for e in events(a, "speech")) for a in (played, heard)]
    wrong, of = _word_errors(*words)
    return (
        quality, f"{heard.scene.meta.bpm:.1f}", f"{sum(a == b for a, b in zip(chords(heard), chords(played), strict=True))} of 24", score("kick"), score("snare"), score("hihat"),
        f"{f1(*bass):.2f}", f"{wrong} of {of}", f"{len(found)} of {len(extra)}", "; ".join(faults) or "none",
    )  # fmt: skip


def demo() -> None:
    """The song of `stemsight demo`, analyzed from its mix alone, against what was played. The bass is moved to the kick from 27.7 to 46.2 s."""
    with ProcessPoolExecutor(len(MODES)) as pool:
        table(("Mode", "BPM (104)", "Chords right", "Kick F1", "Snare F1", "Hi-hat F1", "Bass notes F1", "Words wrong", "Effects reported", "Mix faults"), *pool.map(_demo, MODES))


def _word_errors(truth: str, heard: str) -> tuple[int, int]:
    a, b = (re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-\s]+", " ", t.lower())).split() for t in (truth, heard))
    d = np.arange(len(b) + 1)
    for i, r in enumerate(a, 1):
        before, d[0] = d[0], i
        for j, h in enumerate(b, 1):
            before, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, before + (r != h))
    return int(d[-1]), len(a)


def speech() -> None:
    """Speed and word errors of every recognizer that is ready here, on clear synthetic speech. Needs macOS for its voice."""
    from stemsight.ingest import load_audio
    from stemsight.models.weights import default_cache, is_cached
    from stemsight.plugins import AudioBuffer, PluginContext, can_run
    from stemsight.plugins.registry import discover

    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["say", "-v", "Samantha", "-o", f"{folder}/story.aiff", " ".join(STORY.split())], check=True)
        audio = load_audio(f"{folder}/story.aiff")
    sr, seconds = audio.sample_rate, audio.samples.shape[1] / audio.sample_rate
    rows: list[tuple[object, ...]] = [("Recognizer", "Model", "Ready in", f"{seconds:.0f} s of speech in", "Times real time", "Word errors")]
    registry = discover(entry_points=False, user_dir=None)
    for name, quality in (("faster_whisper", "fast"), ("faster_whisper", "deep"), ("mlx_whisper", "deep")):
        ctx, cls = PluginContext("cpu", default_cache(), {"quality": quality}), registry.get("asr_dictation", name)
        if not can_run(cls, ctx).ok or not all(is_cached(w, default_cache()) for w in cls.downloads(ctx)):
            continue
        plugin, begin = cls(), time.perf_counter()
        plugin.open(ctx)
        plugin.transcribe(AudioBuffer(audio.samples[:, : 4 * sr], sr), [(0, 4 * sr)], ctx)  # the first call also compiles
        ready, took, heard = time.perf_counter() - begin, 1e9, ""
        for _ in range(3 if quality == "fast" or name == "mlx_whisper" else 1):
            begin = time.perf_counter()
            heard = " ".join(s.text for s in plugin.transcribe(AudioBuffer(audio.samples, sr), [(0, audio.samples.shape[1])], ctx))
            took = min(took, time.perf_counter() - begin)
        wrong, words = _word_errors(STORY, heard)
        rows.append((f"`{name}`", plugin.model_name, f"{ready:.0f} s", f"{took:.1f} s", f"{seconds / took:.1f}", f"{wrong} of {words}"))
        plugin.close()
    table(*rows)


def _talking_song(repeats: int) -> tuple[Any, np.ndarray]:
    """A song with nine spoken words over it."""
    from tests.synth.speech import speech_at

    s = song(120, sfx_at=9.3, repeats=repeats)
    voice = speech_at("good morning everyone please listen carefully thank you friends", [2, 2.7, 3.4, 14, 14.7, 15.4, 26, 26.7, 27.4], s.audio.shape[1] / SR + 1, 0.35)
    return s, (0.6 * s.audio + voice[: s.audio.shape[1]]).astype(np.float32)


def _spread(values: list[float], digits: int = 2) -> tuple[str, str, str]:
    return tuple(f"{v:.{digits}f}" for v in (np.median(values), np.percentile(values, 95), max(values)))  # type: ignore[return-value]


def passes() -> None:
    """How long one window of live listening takes, after every model has been opened and used once. Needs macOS for its voice."""
    from stemsight.engine.offline import Options
    from stemsight.live.draft import Drafter
    from stemsight.live.refine import Refiner
    from stemsight.plugins.registry import discover

    registry = discover(entry_points=False, user_dir=None)
    _, x = _talking_song(5)
    rows: list[tuple[object, ...]] = [("Pass", "Window", "Runs", "Median, s", "95%, s", "Longest, s")]
    drafter, took = Drafter(SR, registry), []
    for k in range(41):
        begin = time.perf_counter()
        drafter.step(lambda a, b: x[:, a:b], 2 * SR + k * SR // 2)
        took.append(time.perf_counter() - begin)
    rows.append(("A", "2 s", 40, *_spread(took[1:], 3)))
    for quality in MODES:
        refiner, took = Refiner(Options(quality=quality), registry), []  # type: ignore[arg-type]
        refiner.warm_up(SR, x.shape[0])
        for a in [k * 4 * SR for k in range(6)]:
            begin = time.perf_counter()
            refiner(x[:, a : a + 12 * SR], SR, a, (a, a + 6 * SR), False)
            took.append(time.perf_counter() - begin)
        refiner.close()
        rows.append((f"B, {quality}, with words", "12 s", len(took), *_spread(took)))
    table(*rows)


def live() -> None:
    """A song of 40 s played into the live path in real time, next to the same song analyzed as a file. Needs macOS for its voice."""
    import json

    from stemsight.engine.offline import Options
    from stemsight.live.session import LiveSession
    from stemsight.live.simulate import Simulated
    from stemsight.plugins.registry import discover

    s, x = _talking_song(5)
    speed: list[tuple[object, ...]] = [("Mode", "Drafts after", "Live words after", "One window of Pass B", "Furthest behind", "Done after the end", "Lost", "Null test")]
    good: list[tuple[object, ...]] = [("Mode", "Heard", "Kick F1", "Snare F1", "Hi-hat F1", "Chords right", "Word errors")]

    def score(mode: str, how: str, scene: Any) -> tuple[object, ...]:
        events = [e for t in scene.tracks for e in t.events]
        hits = [(e.start_sec, e.drum) for e in events if e.type == "drum_hit"]
        chords = [e for e in events if e.type == "chord"]
        t = np.arange(0.05, s.chords[-1][1] - 0.05, 0.05)
        right = [next((n for c, d, n in s.chords if c <= u < d), "") == next((c.symbol for c in chords if c.start_sec <= u < c.end_sec), "N") for u in t]
        wrong, words = _word_errors("good morning everyone please listen carefully thank you friends", " ".join(e.text for e in events if e.type == "speech"))
        return (mode, how, *(f"{f1([h for h in hits if h[1] == d], [h for h in s.drums if h[1] == d]):.2f}" for d in ("kick", "snare", "hihat")), f"{np.mean(right):.0%}", f"{wrong} of {words}")

    for quality in MODES:
        with tempfile.TemporaryDirectory() as folder:
            source = Simulated(x, SR, kind="microphone")
            session = LiveSession(source, Path(folder) / "live.stemsight", Options(quality=quality), registry=discover(entry_points=False, user_dir=None), entry_point="measure")  # type: ignore[arg-type]
            project = session.run()
            log = [json.loads(line) for line in (project.root / "log.jsonl").read_text("utf-8").splitlines()]
            facts, windows = log[-1], [d for d in log if d["event"] == "window_refined"]
            begun = next(d["time"] for d in log if d["event"] == "session_started")
            total = (datetime.fromisoformat(facts["time"]) - datetime.fromisoformat(begun)).total_seconds()
            both = [f"{d['p50']:.1f} s, 95% within {d['p95']:.1f} s" if d else "" for d in (facts["draft_latency_sec"], facts["word_latency_sec"], facts["window_sec"])]
            speed.append((quality, *both, f"{max(d['behind_sec'] for d in windows):.1f} s", f"{total - facts['duration_sec']:.1f} s", f"{facts['lost_sec']:g} s", "passed" if project.scene.residual_audit.null_test.passed else "**failed**"))
            good += [score(quality, "live", project.scene), score(quality, "as a file", _analyze(x, quality, speech=True).scene)]
    table(*speed)
    print()
    table(*good)


def real() -> None:
    """Whole songs, from the file to the saved project. There is no right answer to compare with, only the accounting."""
    import librosa

    from stemsight.engine.offline import Options
    from stemsight.service import SceneService

    rows: list[tuple[object, ...]] = [("Song", "Mode", "Took", "Tempo", "Residual", "Explained", "Null test", "Found", "Mix faults")]
    for name in ("choice", "vibeace", "fishin"):
        file = librosa.ex(name, hq=True)
        for quality in MODES:
            with tempfile.TemporaryDirectory() as folder:
                begin = time.perf_counter()
                project = SceneService().analyze(file, Path(folder) / "song.stemsight", Options(quality=quality))
                took = time.perf_counter() - begin
                scene, report = project.scene, project.critique
                count = Counter(e.type for t in scene.tracks for e in t.events)
                words = sum(len(e.words) for t in scene.tracks for e in t.events if e.type == "speech")
                found = {"hits": count["drum_hit"], "notes": count["note"], "chords": count["chord"], "words": words, "sounds": count["sfx"], "unexplained": count["unclassified"]}
                audit = scene.residual_audit
                rows.append((
                    f"{name}, {scene.meta.duration_sec:.0f} s", quality, f"{took:.0f} s", f"{scene.meta.bpm:.1f} BPM", f"{audit.residual_pct:.2f}%",
                    f"{audit.event_coverage_pct:.1f}%", "passed" if audit.null_test.passed else "**failed**",
                    ", ".join(f"{n} {k if n > 1 else k.removesuffix('s')}" for k, n in found.items() if n),
                    ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in Counter(f.check for f in report.findings).items()) if report else "",
                ))  # fmt: skip
    table(*rows)


PARTS = {f.__name__: f for f in (beats, drums, rooms, songs, planted, demo, speech, passes, live, real)}

if __name__ == "__main__":
    warnings.simplefilter("ignore")
    wanted = sys.argv[1:]
    if not wanted or set(wanted) - set(PARTS):
        sys.exit(__doc__)
    for part in wanted:
        print(f"## {part}: {PARTS[part].__doc__}")
        PARTS[part]()

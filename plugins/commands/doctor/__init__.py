"""`stemsight doctor`: what works on this computer, what is missing and how to get it. Downloads nothing."""

import argparse
import json
import platform
from importlib.util import find_spec

from stemsight.plugins import CommandPlugin, can_run


class Doctor(CommandPlugin):
    id = "doctor"
    version = "1.0.0"
    license = "MIT"
    name = "doctor"
    help = "Show what works on this computer and what is missing."

    def run(self, argv, service, ctx):
        import stemsight
        from stemsight.engine.offline import devices
        from stemsight.models.weights import MANIFEST, model_list

        parser = argparse.ArgumentParser("stemsight doctor", description=self.help)
        parser.add_argument("--json", action="store_true", help="print the report as JSON")
        as_json = parser.parse_args(list(argv)).json

        checks = self._checks(service, ctx)
        models = model_list(MANIFEST.values(), service.cache_dir)
        ok = all(status != "problem" for status, _, _ in checks)
        if as_json:
            print(json.dumps({
                "ok": ok, "version": stemsight.__version__, "python": platform.python_version(), "platform": platform.platform(),
                "devices": devices(), "checks": [{"status": s, "name": n, "detail": d} for s, n, d in checks],
                "models": [{"name": m.name, "bytes": m.size, "license": m.license, "downloaded": m.cached} for m in models],
            }, indent=1))  # fmt: skip
            return 0 if ok else 1

        print(f"StemSight {stemsight.__version__} · Python {platform.python_version()} · {platform.platform()} · {', '.join(devices())}\n")
        for status, name, detail in checks:
            print(f"{status:<9}{name:<16}{detail}")
        print(f"\nModels in {service.cache_dir / 'weights'}")
        for m in models:
            print(f"  {m.name:<29}{m.size / 1e6:>7.0f} MB   {m.license or 'license not stated':<20}{'downloaded' if m.cached else 'not downloaded'}")
        return 0 if ok else 1

    def _live(self, service, ctx):
        """Looks at the settings and the installed parts. It never opens the microphone."""
        from stemsight.live.microphone import MicrophoneError, _portaudio
        from stemsight.settings import SettingsError, load, settings_path

        out = []
        try:
            _portaudio()
            mine = load()
            detail = f"allowed, up to {mine.max_minutes:g} min" if mine.microphone_allowed else f"not allowed yet; `stemsight listen` asks you, or edit {settings_path()}"
            out.append(("ok" if mine.microphone_allowed else "off", "microphone", detail))
        except MicrophoneError as e:
            out.append(("missing", "microphone", str(e)))
        except SettingsError as e:
            out.append(("problem", "microphone", str(e)))
        words = next((e for e in service.registry.list("asr_dictation") if e.id == "moonshine"), None)
        ready = can_run(words.cls, ctx) if words else None
        if ready and ready.ok:
            out.append(("ok", "live words", "moonshine, English; other languages appear a few seconds later"))
        else:
            out.append(("missing", "live words", ready.reason if ready else "the moonshine plugin is not there"))
        return out

    def _agents(self):
        from stemsight.settings import SettingsError, load

        try:
            folders = load().folders
        except SettingsError as e:
            return ("problem", "agents", str(e))
        return ("ok", "agents", f"stemsight mcp may use {', '.join(folders) or '~/StemSight, or the folders you name with --allow'}")

    def _checks(self, service, ctx):
        from stemsight.engine.offline import devices
        from stemsight.ingest import files
        from stemsight.models.runtime import BUNDLED, DATA

        registry, out = service.registry, []
        lost = [name for name in BUNDLED if not (DATA / name).is_file()]
        out.append(("problem", "fast analysis", f"missing files: {', '.join(lost)}; install StemSight again") if lost else ("ok", "fast analysis", "works without any download"))

        tools = files.converters()
        out.append(("ok", "M4A and video", f"through {tools[0]}") if tools else ("missing", "M4A and video", "install ffmpeg, or run: pip install 'stemsight[media]'"))

        def usable(kind, skip=()):
            """(ids that work here, reasons for the rest)"""
            good, reasons = [], []
            for entry in registry.list(kind):
                if entry.id not in skip:
                    ready = can_run(entry.cls, ctx)
                    good.append(entry.id) if ready.ok else reasons.append(f"{entry.id}: {ready.reason}")
            return good, reasons

        deep, why = usable("separators", skip=("dsp_hpss",))
        if deep and find_spec("beat_this"):
            out.append(("ok", "deep analysis", f"{', '.join(deep)} on {devices()[0]}, beat_this on cpu"))
        else:
            out.append(("missing", "deep analysis", "; ".join(why) or "run: pip install 'stemsight[deep]'"))
        speech, why = usable("asr_dictation")
        out.append(("ok", "speech", ", ".join(speech)) if speech else ("missing", "speech", "; ".join(why) or "run: pip install 'stemsight[asr]'"))
        out += [*self._live(service, ctx), self._agents()]
        connectors, why = usable("connectors")
        out += [("ok", "connectors", ", ".join(connectors))] if connectors else []
        out += [("missing", "connector", reason) for reason in why]
        out.append(("ok", "plugins", f"{len(registry.entries)} loaded"))
        out += [("problem", p.kind, f"{p.location}: {p.message}") for p in registry.problems]
        return out

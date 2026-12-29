"""Plugin interfaces. A plugin is one folder under plugins/<kind>/<name>/; see docs/BUILDING_A_PLUGIN.md."""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol

import numpy as np

if TYPE_CHECKING:
    from pydantic import BaseModel

    from stemsight.models.weights import Weight
    from stemsight.project import ProjectReader
    from stemsight.service import SceneService

API_VERSION = "1"
Device = Literal["cpu", "mps", "cuda"]


class PluginError(Exception):
    """Base class for failures a plugin raises on purpose."""


class PluginUnavailable(PluginError):
    """A dependency, model file or piece of hardware is missing."""


class ResourceExhausted(PluginError):
    """Out of memory. Core retries with a smaller `segment_scale`, then on the next device."""


class ContractViolation(PluginError):
    """The plugin returned the wrong shape, rate, length or non-finite samples."""


@dataclass(frozen=True, slots=True)
class AudioBuffer:
    samples: np.ndarray  # float32, (channels, frames)
    sample_rate: int
    start_sample: int = 0


def _never() -> bool:
    return False


def _ignore(_: float) -> None:
    return None


@dataclass(frozen=True, slots=True)
class PluginContext:
    device: Device
    cache_dir: Path
    config: Mapping[str, object] = field(default_factory=dict)
    logger: logging.Logger = field(default_factory=lambda: logging.getLogger("stemsight.plugin"))
    cancelled: Callable[[], bool] = _never
    progress: Callable[[float], None] = _ignore


@dataclass(frozen=True, slots=True)
class Availability:
    ok: bool
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class TagSpan:
    label: str
    confidence: float
    start_sample: int
    end_sample: int


@dataclass(frozen=True, slots=True)
class WordSpan:
    text: str
    start_sample: int
    end_sample: int
    confidence: float
    timing: Literal["model", "estimated"]


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    text: str
    start_sample: int
    end_sample: int
    words: Sequence[WordSpan]
    confidence: float
    language: str | None = None
    speaker_id: str | None = None
    is_final: bool = True


class Plugin(ABC):
    id: ClassVar[str]
    version: ClassVar[str]
    license: ClassVar[str]
    api_version: ClassVar[str] = API_VERSION

    @classmethod
    def availability(cls, ctx: PluginContext) -> Availability:
        """Cheap check for dependencies and hardware. Must not download anything."""
        return Availability(True)

    @classmethod
    def downloads(cls, ctx: PluginContext) -> Sequence[Weight]:
        """Files that `open` fetches when they are not cached yet, so that people are told and asked first."""
        return ()

    def open(self, ctx: PluginContext) -> None:  # noqa: B027
        """Load models. Called once before use."""

    def close(self) -> None:  # noqa: B027
        """Release models. Always called, even after a crash."""


def can_run(plugin: type[Plugin], ctx: PluginContext) -> Availability:
    """Ask a plugin whether it works here. One that crashes over the question does not."""
    try:
        return plugin.availability(ctx)
    except PluginUnavailable as e:
        return Availability(False, str(e))
    except Exception as e:  # third-party code may fail in any way
        return Availability(False, f"crashed when asked whether it can run ({type(e).__name__}: {e})")


class SeparatorPlugin(Plugin):
    """Splits a mix into stems. Never compute the residual: core does that from the saved files."""

    stem_roles: ClassVar[Mapping[str, str]]  # stem name -> track role
    method: ClassVar[Literal["neural", "dsp"]] = "neural"
    weights: ClassVar[Sequence[str]] = ()  # names from the weight manifest, recorded in provenance

    @abstractmethod
    def separate(self, mix: AudioBuffer, ctx: PluginContext) -> Mapping[str, AudioBuffer]:
        """Return stems with the mix's exact shape and sample rate. `mix.samples` is read-only."""


class ClassifierPlugin(Plugin):
    labels: ClassVar[Sequence[str]]
    describes_shape_only: ClassVar[bool] = False  # labels like "Impact" never turn an unknown sound into a known one

    @abstractmethod
    def classify(self, audio: AudioBuffer, ctx: PluginContext) -> Sequence[TagSpan]: ...


class ExporterPlugin(Plugin):
    format_name: ClassVar[str]

    @abstractmethod
    def export(self, project: ProjectReader, dest: Path, ctx: PluginContext) -> Sequence[Path]:
        """Write files inside `dest` and return their paths."""


@dataclass(frozen=True, slots=True)
class AgentTool:
    """Something that a connector lets agents do through `stemsight mcp`."""

    name: str
    title: str
    description: str
    args: type[BaseModel]  # must forbid unknown fields
    result: type[BaseModel]
    run: Callable[[Any], BaseModel]  # gets an instance of `args`; raise PluginError with a reason that helps
    writes: bool = False  # makes new files
    replaces: bool = False  # can also replace what is there already, if asked to
    always: bool = False  # also runs while the plugin is unavailable, to say why


class ConnectorPlugin(Plugin):
    @abstractmethod
    def start(self, service: SceneService, ctx: PluginContext) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    def tools(self, service: SceneService, ctx: PluginContext) -> Sequence[AgentTool]:
        """Tools for agents. Called without `start`, and also where the plugin is unavailable, so keep it cheap."""
        return ()


class CommandPlugin(Plugin):
    name: ClassVar[str]
    help: ClassVar[str]

    @abstractmethod
    def run(self, argv: Sequence[str], service: SceneService, ctx: PluginContext) -> int: ...


THEME_COLORS = (
    "background", "surface", "text", "muted", "accent",
    "drums", "bass", "chords_harmony", "melody_lead", "vocals", "sfx_foley", "residual",
)  # fmt: skip


@dataclass(frozen=True, slots=True)
class ThemeTokens:
    name: str
    colors: Mapping[str, str]

    def __post_init__(self) -> None:
        if missing := [k for k in THEME_COLORS if k not in self.colors]:
            raise ValueError(f"theme is missing colors: {', '.join(missing)}")
        for k, v in self.colors.items():
            if not re.fullmatch(r"#[0-9a-fA-F]{6}", v):
                raise ValueError(f"theme color {k} must look like #1a2b3c, got {v!r}")


class ThemePlugin(Plugin):
    """Data only. Usually you just write theme.json and no Python at all."""

    @abstractmethod
    def tokens(self) -> ThemeTokens: ...


class TranscriberStream(Protocol):
    def accept(self, audio: AudioBuffer) -> Sequence[TranscriptSegment]: ...
    def finish(self) -> Sequence[TranscriptSegment]: ...
    def close(self) -> None: ...


class TranscriberPlugin(Plugin):
    """Speech to text. Bundled ones need MIT or Apache-2.0 for both code and weights."""

    weights_license: ClassVar[str]  # SPDX identifier
    languages: ClassVar[Sequence[str]]
    supports_streaming: ClassVar[bool] = False
    supports_word_timestamps: ClassVar[bool] = False
    model_name: ClassVar[str] = ""

    @abstractmethod
    def transcribe(
        self,
        audio: AudioBuffer,
        regions: Sequence[tuple[int, int]],
        ctx: PluginContext,
        language: str | None = None,
    ) -> Sequence[TranscriptSegment]:
        """Transcribe only the given sample ranges of `audio`. Times are samples of `audio`."""

    def open_stream(self, ctx: PluginContext, language: str | None = None) -> TranscriberStream:
        raise PluginUnavailable(f"{self.id} does not support streaming")


KINDS: dict[str, type[Plugin]] = {
    "separators": SeparatorPlugin,
    "classifiers": ClassifierPlugin,
    "exporters": ExporterPlugin,
    "connectors": ConnectorPlugin,
    "themes": ThemePlugin,
    "commands": CommandPlugin,
    "asr_dictation": TranscriberPlugin,
}

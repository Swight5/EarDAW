from typing import TYPE_CHECKING, Any

from .bundle import (  # noqa: F401
    BundleError,
    ProjectReader,
    ProjectWriter,
    check_target,
    is_project,
    read_float_wav,
    sha256_file,
    write_float_wav,
)

if TYPE_CHECKING:
    from .save import save_project  # noqa: F401


def __getattr__(name: str) -> Any:
    """`save_project` brings in the whole engine, so reading a project does not load it."""
    if name == "save_project":
        from .save import save_project

        return save_project
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

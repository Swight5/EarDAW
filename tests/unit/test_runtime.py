import os

import pytest

from eardaw.models import runtime
from eardaw.models.runtime import BUNDLED, DATA
from eardaw.project import sha256_file


def test_shipped_models_are_the_files_we_name_in_every_project():
    assert {p.name for p in DATA.glob("*.onnx")} == set(BUNDLED)
    for name, model in BUNDLED.items():
        assert sha256_file(DATA / name) == model.sha256 and model.license


def test_only_the_note_about_devices_is_hidden_while_onnxruntime_loads(capfd):
    """On virtual machines, such as a codespace, onnxruntime warns about a virtual device before anybody can tell it not to."""
    with runtime._without_device_notes():
        os.write(2, b"\x1b[0;93m2026 [W:onnxruntime:Default, device_discovery.cc:95 GetPciBusId] Skipping pci_bus_id\x1b[m\nsomething else is wrong\n")
    os.write(2, b"later\n")
    assert capfd.readouterr().err == "something else is wrong\nlater\n"


def test_an_import_that_fails_still_says_why(capfd):
    with pytest.raises(ImportError), runtime._without_device_notes():
        os.write(2, b"a library is missing\n")
        raise ImportError
    os.write(2, b"later\n")
    assert capfd.readouterr().err == "a library is missing\nlater\n"

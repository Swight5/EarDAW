from stemsight.models.runtime import BUNDLED, DATA
from stemsight.project import sha256_file


def test_shipped_models_are_the_files_we_name_in_every_project():
    assert {p.name for p in DATA.glob("*.onnx")} == set(BUNDLED)
    for name, model in BUNDLED.items():
        assert sha256_file(DATA / name) == model.sha256 and model.license

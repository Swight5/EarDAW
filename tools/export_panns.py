# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch>=2.6", "onnx>=1.17", "onnxscript>=0.3", "onnxruntime>=1.20", "librosa>=0.11", "numpy>=2"]
# ///
"""Converts the PANNs MobileNetV2 sound tagger to the small ONNX file StemSight ships. Maintainers only.

    uv run tools/export_panns.py MobileNetV2_mAP=0.383.pth class_labels_indices.csv

Checkpoint: https://zenodo.org/records/3987831 (Qiuqiang Kong et al., CC BY 4.0).
Labels: `class_labels_indices.csv` of the AudioSet dataset (Google, CC BY 4.0). Its names come from the AudioSet ontology (CC BY-SA 4.0).
The network below follows the authors' MIT-licensed code, https://github.com/qiuqiangkong/audioset_tagging_cnn.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import pickle
import sys
import tempfile
import types
from pathlib import Path

import librosa
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper
from torch import nn

SHA256 = "22437af9eb5ed1854b5ad285b4a17d5fc566f1a3b23df40db5541f5705ca340f"
OUT = Path(__file__).parents[1] / "src/stemsight/models/data"


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    """The file is an old-style pickle, which could run code. Allow only what it needs to rebuild tensors."""
    allowed = {
        ("collections", "OrderedDict"): collections.OrderedDict,
        ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2,
        ("torch", "FloatStorage"): torch.FloatStorage,
        ("torch", "LongStorage"): torch.LongStorage,
    }

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> object:
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"blocked {module}.{name}")
            return allowed[module, name]

    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise SystemExit(f"{path} is not the expected checkpoint")
    safe = types.SimpleNamespace(Unpickler=Unpickler, load=lambda f, **k: Unpickler(f, **k).load(), __name__="safe")
    return torch.load(path, map_location="cpu", pickle_module=safe, weights_only=False)["model"]


def first(out: int, stride: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(1, out, 3, 1, 1, bias=False), nn.AvgPool2d(stride), nn.BatchNorm2d(out), nn.ReLU6())


class Block(nn.Module):
    def __init__(self, inp: int, out: int, stride: int, expand: int):
        super().__init__()
        mid = inp * expand
        widen = [nn.Conv2d(inp, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU6()] if expand != 1 else []
        self.conv = nn.Sequential(
            *widen, nn.Conv2d(mid, mid, 3, 1, 1, groups=mid, bias=False), nn.AvgPool2d(stride), nn.BatchNorm2d(mid), nn.ReLU6(),
            nn.Conv2d(mid, out, 1, bias=False), nn.BatchNorm2d(out),
        )  # fmt: skip
        self.skip = stride == 1 and inp == out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.skip else self.conv(x)


class Tagger(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        layers, width = [first(32, 2)], 32
        for expand, out, count, stride in [(1, 16, 1, 1), (6, 24, 2, 2), (6, 32, 3, 2), (6, 64, 4, 2), (6, 96, 3, 2), (6, 160, 3, 1), (6, 320, 1, 1)]:
            for i in range(count):
                layers.append(Block(width, out, stride if i == 0 else 1, expand))
                width = out
        layers.append(nn.Sequential(nn.Conv2d(320, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.ReLU6()))
        self.features = nn.Sequential(*layers)
        self.fc1 = nn.Linear(1280, 1024)
        self.fc_audioset = nn.Linear(1024, 527)

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:  # (batch, 1, frames, 64)
        x = self.bn0(logmel.transpose(1, 3)).transpose(1, 3)
        x = self.features(x).mean(dim=3)
        x = x.amax(dim=2) + x.mean(dim=2)
        return torch.sigmoid(self.fc_audioset(torch.relu(self.fc1(x))))


def halve(model: onnx.ModelProto) -> None:
    """Store weights as float16. The runtime casts them back once while loading."""
    casts = []
    for t in list(model.graph.initializer):
        if t.data_type == TensorProto.FLOAT and np.prod(t.dims) > 64:
            small = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "_f16")
            casts.append(helper.make_node("Cast", [small.name], [t.name], to=TensorProto.FLOAT))
            model.graph.initializer.remove(t)
            model.graph.initializer.append(small)
    for node in reversed(casts):
        model.graph.node.insert(0, node)


def forget_the_computer(model: onnx.ModelProto) -> None:
    """PyTorch notes the source file behind every step, which gives away the folders and the name of whoever runs the export."""
    todo = [model]
    while todo:
        part = todo.pop()
        for field, value in part.ListFields():
            if field.name in ("metadata_props", "doc_string"):
                part.ClearField(field.name)
            elif field.message_type is not None:
                todo += [value] if hasattr(value, "ListFields") else list(value)


def main(checkpoint: str, labels: str) -> None:
    state = load_checkpoint(Path(checkpoint))
    mel = librosa.filters.mel(sr=32000, n_fft=1024, n_mels=64, fmin=50, fmax=14000)
    print("mel filter difference:", float(np.abs(mel.T - state["logmel_extractor.melW"].numpy()).max()))
    net = Tagger().eval()
    net.load_state_dict({k: v for k, v in state.items() if not k.startswith(("spectrogram", "logmel"))}, strict=False)
    missing = [k for k in net.state_dict() if k not in state and "num_batches" not in k]
    assert not missing, missing

    example = torch.randn(2, 1, 101, 64) * 15 - 30
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.onnx"
        dims = {0: torch.export.Dim("batch", min=1, max=512), 2: torch.export.Dim("frames", min=32, max=100000)}
        torch.onnx.export(net, (example,), str(raw), input_names=["logmel"], output_names=["scores"], dynamo=True, dynamic_shapes=(dims,), external_data=False)
        model = onnx.load(str(raw))
    halve(model)
    forget_the_computer(model)
    model.doc_string = "PANNs MobileNetV2 (Kong et al., CC BY 4.0), converted to ONNX with 16-bit weights for StemSight."
    onnx.checker.check_model(model)
    onnx.save(model, str(OUT / "panns_mobilenetv2.onnx"))

    session = ort.InferenceSession(str(OUT / "panns_mobilenetv2.onnx"), providers=["CPUExecutionProvider"])
    for frames in (32, 101, 500, 1001):
        x = torch.randn(3, 1, frames, 64) * 15 - 30
        a = net(x).detach().numpy()
        b = session.run(None, {"logmel": x.numpy()})[0]
        print(f"{frames} frames: largest score difference {np.abs(a - b).max():.2e}")
        assert np.abs(a - b).max() < 5e-3
    names = [row["display_name"] for row in csv.DictReader(open(labels, encoding="utf-8"))]
    assert len(names) == 527
    (OUT / "audioset_labels.txt").write_text("\n".join(names) + "\n", "utf-8")
    print("wrote", OUT / "panns_mobilenetv2.onnx", (OUT / "panns_mobilenetv2.onnx").stat().st_size, "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:])

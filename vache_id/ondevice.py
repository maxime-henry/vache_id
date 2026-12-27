"""What a browser needs to recognize cows on the phone itself.

The ReID models and the cow detector are exported to ONNX, and onnxruntime-web runs them (WebGPU, or the CPU
through WebAssembly). Everything is prepared once on the server and kept in `root`: the phone then downloads
these files once and keeps them in its cache. The server runs the same exports with ONNX Runtime (vache_id.engine,
vache_id.detection): faster than PyTorch on its CPU.
"""
import base64
import hashlib
import io
import shutil
import tarfile
import threading
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

from vache_id.detection import PHONE_PROPOSALS, network
from vache_id.networks import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, ReIDNet, load_checkpoint

# Bump when the exported graphs change: browsers then fetch the new files instead of their cached ones.
FORMAT = 3
RUNTIME_VERSION = "1.31.1"
RUNTIME_URL = f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{RUNTIME_VERSION}.tgz"
RUNTIME_SHA512 = "5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw=="
# The WebGPU build: it also runs on the CPU when the phone has no WebGPU.
RUNTIME_FILES = ("ort.webgpu.min.mjs", "ort-wasm-simd-threaded.asyncify.mjs", "ort-wasm-simd-threaded.asyncify.wasm")
MAX_BATCH = 64
# Example frame for tracing the detector; its height and width stay free in the exported graph.
TRACE_SIZE = (405, 720)


class Normalized(torch.nn.Module):
    """A ReID network fed with RGB values in [0, 1], so the browser does not normalize anything itself."""

    def __init__(self, net: ReIDNet):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.net((images - self.mean) / self.std)


def half_weights(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store large float weights in float16, cast back to float32 when the session loads: half the download,
    embeddings unchanged to 1e-5."""
    graph = model.graph
    casts = []
    for weight in list(graph.initializer):
        if weight.data_type == TensorProto.FLOAT and np.prod(weight.dims) >= 1024:
            half = numpy_helper.from_array(numpy_helper.to_array(weight).astype(np.float16), f"{weight.name}_f16")
            graph.initializer.remove(weight)
            graph.initializer.append(half)
            casts.append(helper.make_node("Cast", [half.name], [weight.name], to=TensorProto.FLOAT))
    for cast in reversed(casts):
        graph.node.insert(0, cast)
    return model


def _save(export, path: Path) -> None:
    """Run `export(file)`, then shrink the weights and move the result in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".partial")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            export(temporary)
        onnx.save(half_weights(onnx.load(temporary)), temporary)
        temporary.replace(path)
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Impossible de préparer le modèle pour le téléphone : {error}") from error


def export_reid(net: ReIDNet, path: Path) -> None:
    model = Normalized(net.cpu().eval()).eval()
    example = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)
    _save(lambda file: torch.onnx.export(
        model, (example,), file, input_names=["images"], output_names=["embeddings"], dynamo=True, verbose=False,
        external_data=False, dynamic_shapes={"images": {0: torch.export.Dim("batch", min=1, max=MAX_BATCH)}}), path)


def _blocks(height: int, width: int) -> torch.Tensor:
    """Colored rectangles on gray: enough "objects" for every step of the detector to see some while tracing.

    Traced on noise, the region proposal step finds nothing and the exported graph keeps that empty path.
    """
    generator = torch.Generator().manual_seed(0)
    image = torch.full((3, height, width), 0.5)
    for _ in range(40):
        top = int(torch.randint(0, height - 40, (1,), generator=generator))
        left = int(torch.randint(0, width - 40, (1,), generator=generator))
        bottom = top + int(torch.randint(20, height // 2, (1,), generator=generator))
        right = left + int(torch.randint(20, width // 2, (1,), generator=generator))
        image[:, top:bottom, left:right] = torch.rand(3, 1, 1, generator=generator)
    return image


def export_detector(path: Path, proposals: int = PHONE_PROPOSALS) -> None:
    # torch.export cannot follow the detector's data-dependent steps: it goes through the TorchScript exporter.
    net, _ = network(proposals)
    example = _blocks(*TRACE_SIZE)
    _save(lambda file: torch.onnx.export(
        net, ([example],), file, input_names=["image"], output_names=["boxes", "labels", "scores"], dynamo=False,
        opset_version=17, dynamic_axes={"image": {1: "height", 2: "width"}, "boxes": {0: "found"},
                                        "labels": {0: "found"}, "scores": {0: "found"}}), path)


def download_runtime(folder: Path) -> None:
    try:
        with urllib.request.urlopen(RUNTIME_URL, timeout=120) as response:
            archive = response.read()
    except OSError as error:
        raise RuntimeError(f"Impossible de télécharger onnxruntime-web : {error}") from error
    if base64.b64encode(hashlib.sha512(archive).digest()).decode() != RUNTIME_SHA512:
        raise RuntimeError("Le téléchargement d'onnxruntime-web est corrompu.")
    temporary = folder.with_suffix(".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        for name in RUNTIME_FILES:
            (temporary / name).write_bytes(package.extractfile(f"package/dist/{name}").read())
    shutil.rmtree(folder, ignore_errors=True)
    temporary.replace(folder)


class OnDevice:
    """Prepares each file once, on first request, and keeps it in `root`."""

    def __init__(self, root: Path):
        self.root = root
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()

    def _lock(self, name: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(name, threading.Lock())

    def model_path(self, model_id: str) -> Path:
        return self.root / f"{model_id}.v{FORMAT}.onnx"

    def model(self, model_id: str, checkpoint: Path) -> Path:
        path = self.model_path(model_id)
        with self._lock(path.name):
            if not path.exists():
                export_reid(load_checkpoint(checkpoint)[0], path)
        return path

    def detector(self, proposals: int = PHONE_PROPOSALS) -> Path:
        """The detector for phones, or with another number of region proposals the one the server runs."""
        suffix = "" if proposals == PHONE_PROPOSALS else f"-{proposals}"
        path = self.root / f"detector{suffix}.v{FORMAT}.onnx"
        with self._lock(path.name):
            if not path.exists():
                export_detector(path, proposals)
        return path

    def runtime(self, name: str) -> Path:
        folder = self.root / f"onnxruntime-web-{RUNTIME_VERSION}"
        with self._lock(folder.name):
            if not all((folder / item).exists() for item in RUNTIME_FILES):
                download_runtime(folder)
        return folder / name

    def forget(self, model_id: str) -> None:
        with self._lock(self.model_path(model_id).name):
            self.model_path(model_id).unlink(missing_ok=True)

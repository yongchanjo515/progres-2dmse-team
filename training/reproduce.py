"""원본의 모델 로딩과 학습 데이터 유틸리티. 실험은 run_job.py로 수행한다."""

from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def catalog():
    return read(ROOT / "manifests/checkpoints.json")


def runtime(device):
    import torch
    import pilot as p
    from model import ElasticProgres
    from deep_head import DeepHeadProgres

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(42)
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable; use --device cpu or install the pinned CUDA build."
        )
    return torch, p, ElasticProgres, DeepHeadProgres, dev


def load_graphs(mf):
    import numpy as np
    import torch
    from upstream_core import coords_to_graph

    coords = {
        sid: torch.tensor(np.loadtxt(ROOT / "data/coords" / sid), dtype=torch.float32)
        for sid in mf["families"]
    }
    return coords, {sid: coords_to_graph(x) for sid, x in coords.items()}


def get_model(record, device):
    import torch
    from model import ElasticProgres
    from deep_head import DeepHeadProgres

    path = ROOT / record["path"]
    assert digest(path) == record["sha256"], record["id"]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cls = (
        DeepHeadProgres
        if ck.get("independent_deep_head_depth") == 6
        else ElasticProgres
    )
    return cls.from_checkpoint(ck).to(device).eval()

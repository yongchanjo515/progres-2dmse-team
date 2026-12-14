"""GPU 한 장에 실험을 하나씩 배정하고, 완료된 결과를 마운트한 볼륨으로 복사한다."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

import train_controls as train

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from embedding_study import recall

ROOT = Path(__file__).resolve().parent
CASES = {
    "pilot": [(42, "D")],
    "core": [(s, m) for s in range(42, 47) for m in ("D", "W")],
    "full": [(s, m) for s in range(42, 47) for m in ("D", "W", "M")],
}
REFERENCES = {"F": "d6_128", "DW": "two_d"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path, truth):
    with np.load(path, allow_pickle=False) as data:
        scores = {}
        for depth in ("3", "6"):
            vectors = data[depth].astype(np.float64)
            assert vectors.shape == (sum(truth.shape), 128)
            for dim in (8, 16, 32, 64, 96, 128):
                hits = recall(vectors[:, :dim], truth).mean(axis=1)
                scores[f"{depth}_{dim}"] = dict(zip(("R10", "R100"), hits.tolist()))
    return scores


def verify_archive(path, method, seed, manifest_hash, initial_hash):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError(f"손상된 결과 파일 {path}")
        env = json.loads(archive.read("environment.json"))
        complete = json.loads(archive.read("completion.json"))
        assert complete["state"] == "complete" and complete["method"] == method
        assert complete["seed"] == seed and complete["steps"] == 3000
        assert (
            env["manifest_sha256"] == manifest_hash
            and env["initial_checkpoint_sha256"] == initial_hash
        )
        assert env["training_settings"] == [
            list(p) for p in train.METHOD_SPECS[method]["settings"]
        ]
        assert archive.getinfo("out.npz").file_size > 0
        checkpoint = archive.read("checkpoint_" + complete["mode"] + ".pt")
        assert hashlib.sha256(checkpoint).hexdigest() == complete["checkpoint_sha256"]
        return json.loads(archive.read("scores.json"))


def reference_outputs(runtime, output, truth, seed, name):
    """기존 F와 DW는 재학습 없이 같은 GPU에서 평가해 원출력만 보존한다."""
    path = ROOT / "models/checkpoints" / f"{REFERENCES[name]}_seed{seed}.pt"
    target = output / f"{name}_{seed}.zip"
    if target.exists():
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None and z.getinfo("out.npz").file_size
            assert json.loads(z.read("source.json"))["sha256"] == sha(path)
        return
    ck, model = train.load_model_from_checkpoint(runtime, path)
    assert ck["seed"] == seed and ck["manifest_sha256"] == runtime.manifest_sha256
    with tempfile.TemporaryDirectory() as tmp:
        sub = Path(tmp) / "reference"
        sub.mkdir()
        train.export_raw_outputs(runtime, model, sub / "out.npz")
        train.write_json(sub / "scores.json", evaluate(sub / "out.npz", truth))
        train.write_json(
            sub / "source.json",
            {
                "name": path.name,
                "sha256": sha(path),
                "seed": seed,
                "settings": ck["training_settings"],
                "new_training": False,
                "manifest_sha256": runtime.manifest_sha256,
            },
        )
        item = Path(
            shutil.make_archive(str(Path(tmp) / "verified"), "zip", root_dir=sub)
        )
        shutil.copyfile(item, target)
        assert sha(item) == sha(target)
    print("기존 모델 평가 완료", target, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scope", choices=CASES)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU가 보이지 않습니다. CPU 학습을 시작하지 않습니다.")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(
        "GPU",
        torch.cuda.get_device_name(),
        "torch",
        torch.__version__,
        "numpy",
        np.__version__,
        flush=True,
    )
    runtime = train.load_runtime(ROOT, "cuda")
    m = runtime.manifest
    assert not set(m["validation_query_ids"]).intersection(m["gallery_ids"])
    f = m["families"]
    truth = np.array(
        [[f[q] == f[g] for g in m["gallery_ids"]] for q in m["validation_query_ids"]]
    )
    assert truth.shape == (100, 4000) and truth.any(1).all()
    initial_hash = sha(ROOT / "models/progres_pretrained.pt")
    for seed, method in CASES[args.scope]:
        dest = output / f"{method}_{seed}.zip"
        check = (method, seed, runtime.manifest_sha256, initial_hash)
        if dest.exists():
            verify_archive(dest, *check)
            print("이미 완료", dest, flush=True)
            continue
        start = time.monotonic()
        with tempfile.TemporaryDirectory() as folder:
            local = Path(folder)
            train.run_case(runtime, local, method, seed, 3000)
            case = train.case_paths(local, method, seed, 3000)
            scores = evaluate(case.outputs, truth)
            train.write_json(case.case_dir / "scores.json", scores)
            train.write_json(
                case.case_dir / "versions.json",
                {
                    "gpu": torch.cuda.get_device_name(),
                    "pytorch": str(torch.__version__),
                    "numpy": np.__version__,
                    "cuda": torch.version.cuda,
                    "elapsed_including_evaluation": time.monotonic() - start,
                },
            )
            item = Path(
                shutil.make_archive(
                    str(local / "result"), "zip", root_dir=case.case_dir
                )
            )
            verify_archive(item, *check)
            if dest.exists():
                raise FileExistsError(dest)
            shutil.copyfile(item, dest)
            if sha(dest) != sha(item):
                raise ValueError(f"볼륨 복사 오류 {dest}")
            print(
                "저장 완료",
                dest,
                round(time.monotonic() - start, 1),
                "초",
                scores["3_32"],
                flush=True,
            )
    if args.scope != "pilot":
        for seed in range(42, 47):
            for name in REFERENCES:
                reference_outputs(runtime, output, truth, seed, name)


if __name__ == "__main__":
    main()

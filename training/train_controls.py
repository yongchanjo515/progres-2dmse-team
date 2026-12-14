"""추가 대조 실험용 공유 헤드 학습 실행기.

원본 pilot.py / reproduce.py의 학습 함수와 데이터 로더를 그대로 재사용한다.
새 결과만 지정한 출력 폴더 아래에 만들고, 완료된 case는 재사용한다.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


DEFAULT_SEEDS = [42, 43, 44, 45, 46]
DEFAULT_METHODS = ["D", "W", "M"]
EARLY_DEPTH = 3
BATCH_SIZE = 8
FIXED_LR = 1e-5
FIXED_NOISE = 1.0
LOG_EVERY = 100

METHOD_SPECS: dict[str, dict[str, Any]] = {
    "D": {"mode": "control_depth", "settings": [(6, 128), (3, 128)]},
    "W": {"mode": "control_width", "settings": [(6, 128), (6, 32)]},
    "M": {
        "mode": "control_multi",
        "settings": [(6, 128), (6, 64), (6, 32), (6, 16), (6, 8)],
    },
    "DW": {"mode": "2d_task_only", "settings": None},
    "F": {"mode": "continued_full", "settings": None},
}


@dataclass
class Runtime:
    package: Path
    reproduce: Any
    pilot: Any
    torch: Any
    elastic_cls: Any
    device: Any
    manifest: dict[str, Any]
    coords: dict[str, Any]
    graphs: dict[str, Any]
    manifest_sha256: str


@dataclass
class Paths:
    case_dir: Path
    checkpoint: Path
    training_log: Path
    training_resources: Path
    batch_rng_hash: Path
    environment: Path
    completion: Path
    outputs: Path


def write_json(path: Path, obj: object) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def parse_csv_or_space(values: list[str]) -> list[str]:
    items: list[str] = []
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if part:
                items.append(part)
    return items


def parse_methods(values: list[str]) -> list[str]:
    methods = [item.upper() for item in parse_csv_or_space(values)]
    bad = [item for item in methods if item not in METHOD_SPECS]
    if bad:
        raise SystemExit(f"Unknown methods: {', '.join(bad)}")
    seen: set[str] = set()
    ordered: list[str] = []
    for method in methods:
        if method not in seen:
            seen.add(method)
            ordered.append(method)
    return ordered


def parse_seeds(values: list[str]) -> list[int]:
    seeds = [int(item) for item in parse_csv_or_space(values)]
    bad = [seed for seed in seeds if seed not in DEFAULT_SEEDS]
    if bad:
        raise SystemExit(f"Seeds must be chosen from {DEFAULT_SEEDS}. Got: {bad}")
    seen: set[int] = set()
    ordered: list[int] = []
    for seed in seeds:
        if seed not in seen:
            seen.add(seed)
            ordered.append(seed)
    return ordered


def install_einops_fallback() -> None:
    if "einops" in sys.modules or importlib.util.find_spec("einops") is not None:
        return
    try:
        import functorch.einops as functorch_einops  # type: ignore[import-untyped]
    except ImportError as exc:
        raise SystemExit(
            "einops is required. Install it or provide functorch.einops."
        ) from exc
    sys.modules["einops"] = functorch_einops


def resolve_package_root(path: Path) -> Path:
    path = path.resolve()
    if (path / "pilot.py").is_file() and (path / "reproduce.py").is_file():
        return path
    candidates = []
    for root in [path, *[p for p in path.iterdir() if p.is_dir()]]:
        if (root / "pilot.py").is_file() and (root / "reproduce.py").is_file():
            candidates.append(root.resolve())
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SystemExit(f"Could not find pilot.py and reproduce.py under {path}")
    raise SystemExit(f"Multiple package roots found under {path}: {candidates}")


def load_runtime(package: Path, device_name: str) -> Runtime:
    install_einops_fallback()
    sys.path.insert(0, str(package))
    reproduce = importlib.import_module("reproduce")
    pilot = importlib.import_module("pilot")
    torch, pilot_from_runtime, elastic_cls, _deep_cls, device = reproduce.runtime(
        device_name
    )
    assert pilot_from_runtime is pilot
    manifest = reproduce.read(package / "data/scale_manifest.json")
    coords, graphs = reproduce.load_graphs(manifest)
    return Runtime(
        package=package,
        reproduce=reproduce,
        pilot=pilot,
        torch=torch,
        elastic_cls=elastic_cls,
        device=device,
        manifest=manifest,
        coords=coords,
        graphs=graphs,
        manifest_sha256=reproduce.digest(package / "data/scale_manifest.json"),
    )


def case_paths(out_root: Path, method: str, seed: int, steps: int) -> Paths:
    seed_name = f"seed{seed}" if steps == 3000 else f"seed{seed}_steps{steps}"
    case_dir = out_root / method / seed_name
    mode = METHOD_SPECS[method]["mode"]
    return Paths(
        case_dir=case_dir,
        checkpoint=case_dir / f"checkpoint_{mode}.pt",
        training_log=case_dir / f"training_{mode}.json",
        training_resources=case_dir / "training_resources.json",
        batch_rng_hash=case_dir / "batch_rng_hash.json",
        environment=case_dir / "environment.json",
        completion=case_dir / "completion.json",
        outputs=case_dir / "out.npz",
    )


def completed(paths: Paths, method: str, seed: int, steps: int) -> bool:
    if not paths.completion.is_file():
        return False
    try:
        info = json.loads(paths.completion.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    required = [
        paths.checkpoint,
        paths.training_log,
        paths.training_resources,
        paths.batch_rng_hash,
        paths.outputs,
    ]
    if not all(path.is_file() for path in required):
        return False
    if info.get("state") != "complete":
        return False
    if (
        info.get("method") != method
        or info.get("seed") != seed
        or info.get("steps") != steps
    ):
        return False
    return validate_outputs(paths.outputs)


def validate_outputs(path: Path) -> bool:
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            if keys != {"3", "6"}:
                return False
            for key in ["3", "6"]:
                arr = data[key]
                if (
                    arr.dtype != np.float32
                    or arr.ndim != 2
                    or arr.shape[1] != 128
                    or not np.isfinite(arr).all()
                ):
                    return False
    except Exception:
        return False
    return True


def build_train_args(seed: int, steps: int, manifest_sha256: str) -> SimpleNamespace:
    return SimpleNamespace(
        seed=seed,
        steps=steps,
        lr=FIXED_LR,
        early_depth=EARLY_DEPTH,
        noise=FIXED_NOISE,
        log_every=LOG_EVERY,
        eval_at=[],
        alignment_weight=0.0,
        alignment_temperature=0.1,
        distillation_weight=0.0,
        distillation_temperature=0.1,
        direct_weight=0.0,
        shallow_task_weight=1.0,
        manifest_sha256=manifest_sha256,
    )


def training_settings_for(runtime: Runtime, method: str) -> list[tuple[int, int]]:
    spec = METHOD_SPECS[method]
    if spec["settings"] is not None:
        return [tuple(item) for item in spec["settings"]]
    return [
        tuple(item)
        for item in runtime.pilot.training_settings(spec["mode"], EARLY_DEPTH)
    ]


def patch_training_settings(runtime: Runtime):
    original = runtime.pilot.training_settings

    def patched(mode: str, early_depth: int):
        for spec in METHOD_SPECS.values():
            if mode == spec["mode"] and spec["settings"] is not None:
                return [tuple(item) for item in spec["settings"]]
        return original(mode, early_depth)

    runtime.pilot.training_settings = patched
    return original


def load_model_from_checkpoint(runtime: Runtime, checkpoint_path: Path):
    checkpoint = runtime.torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model = runtime.elastic_cls.from_checkpoint(checkpoint).to(runtime.device).eval()
    return checkpoint, model


def export_raw_outputs(runtime: Runtime, model, out_path: Path) -> None:
    ids = runtime.manifest["gallery_ids"] + runtime.manifest["validation_query_ids"]
    buffers: dict[int, list[np.ndarray]] = {3: [], 6: []}
    model.eval()
    with runtime.torch.no_grad():
        for start in range(0, len(ids), BATCH_SIZE):
            batch_ids = ids[start : start + BATCH_SIZE]
            batch = runtime.pilot.collate(
                [runtime.graphs[item] for item in batch_ids], runtime.device
            )
            raw = model(batch, (3, 6))
            for depth in [3, 6]:
                arrays = raw[depth].detach().cpu().to(runtime.torch.float32).numpy()
                assert arrays.shape[1] == 128
                buffers[depth].append(arrays)
    outputs = {
        str(depth): np.concatenate(buffers[depth], axis=0).astype(
            np.float32, copy=False
        )
        for depth in [3, 6]
    }
    expected = len(ids)
    for key, value in outputs.items():
        assert value.shape == (expected, 128), (key, value.shape, expected)
    np.savez(out_path, **outputs)
    if not validate_outputs(out_path):
        raise RuntimeError(f"Failed to validate {out_path}")


def save_environment(
    paths: Paths,
    runtime: Runtime,
    method: str,
    seed: int,
    steps: int,
    settings: list[tuple[int, int]],
) -> None:
    if paths.environment.exists():
        return
    write_json(
        paths.environment,
        {
            "method": method,
            "mode": METHOD_SPECS[method]["mode"],
            "seed": seed,
            "steps": steps,
            "device": str(runtime.device),
            "package": str(runtime.package),
            "precision": "FP32; TF32 off",
            "batch_size": 12,
            "eval_batch_size": BATCH_SIZE,
            "training_settings": settings,
            "early_depth": EARLY_DEPTH,
            "lr": FIXED_LR,
            "noise": FIXED_NOISE,
            "manifest_sha256": runtime.manifest_sha256,
            "initial_checkpoint_sha256": runtime.reproduce.digest(
                runtime.package / "models/progres_pretrained.pt"
            ),
        },
    )


def ensure_training_artifacts(
    runtime: Runtime, paths: Paths, method: str, seed: int, steps: int
) -> None:
    settings = training_settings_for(runtime, method)
    paths.case_dir.mkdir(parents=True, exist_ok=True)
    save_environment(paths, runtime, method, seed, steps, settings)

    can_reuse = (
        paths.checkpoint.exists()
        and paths.training_log.exists()
        and paths.training_resources.exists()
        and paths.batch_rng_hash.exists()
    )
    if can_reuse:
        checkpoint = runtime.torch.load(
            paths.checkpoint, map_location="cpu", weights_only=True
        )
        if (
            checkpoint.get("seed") == seed
            and checkpoint.get("steps") == steps
            and checkpoint.get("training_settings") == settings
        ):
            return
        raise SystemExit(f"Existing checkpoint metadata mismatch at {paths.checkpoint}")

    if any(
        path.exists()
        for path in [
            paths.checkpoint,
            paths.training_log,
            paths.training_resources,
            paths.batch_rng_hash,
        ]
    ):
        raise SystemExit(
            f"Partial artifacts already exist in {paths.case_dir}. Use a fresh --out or clean only that case."
        )

    original = patch_training_settings(runtime)
    try:
        model = runtime.elastic_cls().to(runtime.device)
        model.load_released_state(runtime.pilot.load_weights())
        args = build_train_args(seed, steps, runtime.manifest_sha256)
        resources = runtime.pilot.train(
            model,
            METHOD_SPECS[method]["mode"],
            runtime.manifest,
            runtime.coords,
            runtime.graphs,
            args,
            runtime.device,
            paths.case_dir,
        )
    finally:
        runtime.pilot.training_settings = original
    write_json(paths.training_resources, [resources])
    write_json(
        paths.batch_rng_hash,
        {
            "batch_id_trace_sha256": resources["batch_id_trace_sha256"],
            "cpu_rng_end_sha256": resources["cpu_rng_end_sha256"],
            "seconds": resources["seconds"],
            "seconds_per_step": resources["seconds_per_step"],
            "seen_domains": resources["seen_domains"],
            "seen_families": resources["seen_families"],
        },
    )
    if runtime.device.type == "cuda":
        runtime.torch.cuda.empty_cache()


def finalize_case(
    runtime: Runtime, paths: Paths, method: str, seed: int, steps: int
) -> None:
    checkpoint, model = load_model_from_checkpoint(runtime, paths.checkpoint)
    export_raw_outputs(runtime, model, paths.outputs)
    write_json(
        paths.completion,
        {
            "state": "complete",
            "method": method,
            "mode": METHOD_SPECS[method]["mode"],
            "seed": seed,
            "steps": steps,
            "device": str(runtime.device),
            "checkpoint_sha256": runtime.reproduce.digest(paths.checkpoint),
            "training_log": paths.training_log.name,
            "out": paths.outputs.name,
            "gallery_count": len(runtime.manifest["gallery_ids"]),
            "query_count": len(runtime.manifest["validation_query_ids"]),
            "output_keys": ["3", "6"],
            "output_dtype": "float32",
            "output_order": "gallery_then_query",
            "checkpoint_training_settings": checkpoint["training_settings"],
        },
    )
    del model
    if runtime.device.type == "cuda":
        runtime.torch.cuda.empty_cache()


def run_case(
    runtime: Runtime, out_root: Path, method: str, seed: int, steps: int
) -> str:
    paths = case_paths(out_root, method, seed, steps)
    if completed(paths, method, seed, steps):
        print(f"SKIP {method} seed{seed} already complete", flush=True)
        return "skipped"
    print(f"START {method} seed{seed} steps={steps}", flush=True)
    ensure_training_artifacts(runtime, paths, method, seed, steps)
    finalize_case(runtime, paths, method, seed, steps)
    print(f"DONE  {method} seed{seed}", flush=True)
    return "done"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package",
        type=Path,
        required=True,
        help="pilot.py/reproduce.py가 있는 패키지 루트",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="새 결과를 저장할 출력 루트"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument(
        "--seeds", nargs="+", default=[str(seed) for seed in DEFAULT_SEEDS]
    )
    parser.add_argument("--steps", type=int, default=3000)
    args = parser.parse_args()

    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")

    package = resolve_package_root(args.package)
    out_root = args.out.resolve()
    methods = parse_methods(args.methods)
    seeds = parse_seeds(args.seeds)
    runtime = load_runtime(package, args.device)

    done = skipped = 0
    for method in methods:
        for seed in seeds:
            status = run_case(runtime, out_root, method, seed, args.steps)
            done += status == "done"
            skipped += status == "skipped"

    write_json(
        out_root / "run_summary.json",
        {
            "package": str(package),
            "device": str(runtime.device),
            "methods": methods,
            "seeds": seeds,
            "steps": args.steps,
            "completed_now": done,
            "reused_completed": skipped,
        },
    )
    print(f"SUMMARY done={done} skipped={skipped}", flush=True)


if __name__ == "__main__":
    main()

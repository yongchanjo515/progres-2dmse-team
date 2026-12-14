"""Run checkpoint parity checks, untrained truncation baselines and a small training pilot."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import random
import statistics
import time

import numpy as np
import torch
from torch.nn.functional import normalize

from model import ElasticProgres, collate, embedding, relation_alignment, supervised_contrastive
from upstream_core import Model, coords_to_graph

ROOT = Path(__file__).resolve().parent
SETTINGS = [(6, 128), (6, 32), (4, 128), (4, 32)]


def settings_for(early_depth):
    return [(6, 128), (6, 32), (early_depth, 128), (early_depth, 32)]


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_weights():
    checkpoint = torch.load(ROOT / "models/progres_pretrained.pt", map_location="cpu", weights_only=True)
    return checkpoint["model"]


def correctness_checks(state, graphs, early_depth=4):
    reference = Model().eval()
    reference.load_state_dict(state, strict=True)
    elastic = ElasticProgres().eval()
    elastic.load_state_dict(state, strict=True)
    sample = sorted(graphs.values(), key=lambda g: g.num_nodes)
    sample = [sample[0], sample[len(sample)//2], sample[-1]]
    with torch.no_grad():
        expected = torch.cat([reference(g) for g in sample])
        result = normalize(elastic(collate(sample, "cpu"), (6,))[6], dim=1)
    error = (result - expected).abs().max().item()
    torch.testing.assert_close(result, expected, rtol=2e-4, atol=2e-5)
    counts = [0] * 6
    handles = []
    for i, layer in enumerate(elastic.layers):
        def hook(_module, _args, _output, index=i):
            counts[index] += 1
        handles.append(layer.register_forward_hook(hook))
    with torch.no_grad():
        early = elastic(collate(sample[:1], "cpu"), (early_depth,))[early_depth]
        prefix = embedding(early, 32)
    for handle in handles:
        handle.remove()
    assert counts == [1] * early_depth + [0] * (6 - early_depth), counts
    torch.testing.assert_close(prefix.norm(dim=1), torch.ones(1))
    return {"full_output_matches_upstream": True, "max_absolute_error": error,
            "reference_lengths": [g.num_nodes for g in sample], "early_exit_layer_calls": counts,
            "early_depth": early_depth,
            "prefix_unit_norm": True}


@torch.no_grad()
def encode(model, ids, graphs, depth, batch_size, device):
    model.eval()
    # Warm up one shape; loading/graph construction is measured separately, not here.
    model(collate([graphs[d] for d in ids[:batch_size]], device), (depth,))
    sync(device)
    start = time.perf_counter()
    values = []
    for start_i in range(0, len(ids), batch_size):
        batch = collate([graphs[d] for d in ids[start_i:start_i + batch_size]], device)
        values.append(model(batch, (depth,))[depth].cpu())
    sync(device)
    return torch.cat(values), time.perf_counter() - start


def evaluate(model, manifest, graphs, device, batch_size, tag, out_dir, early_depth=4):
    queries = manifest["validation_query_ids"]
    gallery = manifest["gallery_ids"]
    families = manifest["families"]
    # The gallery excludes every official validation/test query, not only self matches.
    assert not set(queries) & set(gallery)
    relevance = torch.tensor([[families[q] == families[g] for g in gallery] for q in queries])
    assert bool((relevance.sum(1) > 0).all())
    results, query_rows = [], []
    for depth in [6, early_depth]:
        raw_gallery, gallery_s = encode(model, gallery, graphs, depth, batch_size, device)
        raw_query, query_s = encode(model, queries, graphs, depth, batch_size, device)
        for dim in [128, 32]:
            zg, zq = embedding(raw_gallery, dim), embedding(raw_query, dim)
            # CPU exact search, held constant for all settings. No ANN approximation.
            scores = zq @ zg.T
            order = scores.argsort(dim=1, descending=True, stable=True)
            relevant_sorted = relevance.gather(1, order)
            recall = {}
            for k in [1, 5, 10, 20, 50, 100]:
                per_query = relevant_sorted[:, :k].sum(1) / relevance.sum(1)
                recall[f"recall@{k}"] = per_query.mean().item()
                for i, query in enumerate(queries):
                    query_rows.append({"method": tag, "depth": depth, "dimension": dim,
                                       "query": query, "family": families[query], "k": k,
                                       "recall": per_query[i].item(), "relevant_in_gallery": relevance[i].sum().item()})
            row = {"method": tag, "depth": depth, "dimension": dim,
                   **recall, "top1_family_accuracy": relevant_sorted[:, 0].float().mean().item(),
                   "query_encoding_batch_seconds": query_s,
                   "query_encoding_ms_per_domain": query_s * 1000 / len(queries),
                   "gallery_encoding_seconds": gallery_s,
                   "gallery_vector_bytes_fp32": len(gallery) * dim * 4,
                   "timing_scope": "prebuilt CPU graphs + padded collation + device transfers + encoder; batched, one repeat"}
            results.append(row)
            print(f"{tag:20} ({depth},{dim:3}) Recall@10={recall['recall@10']:.4f} "
                  f"Top1={row['top1_family_accuracy']:.4f}", flush=True)
    with (out_dir / f"queries_{tag}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=query_rows[0].keys()); writer.writeheader(); writer.writerows(query_rows)
    return results


def save_checkpoint(model, mode, step, args, path):
    torch.save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "mode": mode, "steps": step, "seed": args.seed, "lr": args.lr,
                "alignment_weight": args.alignment_weight if mode == "2d_kl" else 0,
                "alignment_temperature": args.alignment_temperature if mode == "2d_kl" else None,
                "alignment_definition": "mean KL(p_deep.detach || p_shallow), batch pair similarities, excluding self" if mode == "2d_kl" else None,
                "early_depth": args.early_depth, "settings": settings_for(args.early_depth),
                "training_settings": training_settings(mode, args.early_depth),
                "separate_head_depth": getattr(model, "separate_head_depth", None),
                "head_definition": "independent early node_dec and graph_dec, copied from released shared head; 128/32D prefixes share the early head" if getattr(model, "separate_head_depth", None) is not None else "shared node_dec and graph_dec",
                "distillation": {"weight": args.distillation_weight, "temperature": args.distillation_temperature,
                    "teacher": "released fixed 6-layer/128D", "teacher_checkpoint_sha256": hashlib.sha256((ROOT / "models/progres_pretrained.pt").read_bytes()).hexdigest(),
                    "definition": "mean KL(p_teacher_6_128.detach || p_student_output) across all four settings; batch nonself similarities; same noisy input"} if mode == "2d_fixed_teacher" else None,
                "hybrid_distillation": {"direct_weight": args.direct_weight, "relation_weight": args.distillation_weight,
                    "temperature": args.distillation_temperature, "direct_setting": (6, 128),
                    "shallow_task_weight": getattr(args, "shallow_task_weight", 1.0),
                    "task_reduction": "(L6_128 + L6_32 + w*Learly_128 + w*Learly_32)/4; fixed denominator",
                    "relation_settings": [(args.early_depth, 128), (args.early_depth, 32)],
                    "teacher_checkpoint_sha256": hashlib.sha256((ROOT / "models/progres_pretrained.pt").read_bytes()).hexdigest(),
                    "definition": "weighted four-task SupCon with fixed denominator4 + direct_weight * 0.5*mean(||z_6_128-z_teacher||^2) + relation_weight * mean(KL teacher-full128 || shallow128/32); normalized vectors, same noisy batch"} if mode == "2d_hybrid_teacher" else None,
                "manifest_sha256": args.manifest_sha256}, path)


def training_settings(mode, early_depth):
    return {"continued_full": [(6, 128)], "dedicated_early32": [(early_depth, 32)],
            "mrl": [(6, 128), (6, 32)], "2d_task_only": settings_for(early_depth),
            "2d_kl": settings_for(early_depth), "2d_fixed_teacher": settings_for(early_depth),
            "2d_hybrid_teacher": settings_for(early_depth)}[mode]


def direct_embedding_alignment(student, teacher):
    # Unit vectors: half squared L2 distance equals 1 - cosine similarity.
    return 0.5 * (student - teacher.detach()).square().sum(dim=1).mean()


def shallow_weighted_task_loss(losses, early_depth, multiplier):
    # Keep the full-depth coefficients and teacher-loss weights unchanged.
    return torch.stack([value * (multiplier if key.startswith(f"{early_depth}_") else 1.0)
                        for key, value in losses.items()]).mean()


def train(model, mode, manifest, coords, graphs, args, device, out_dir, evaluate_checkpoint=None):
    teacher = None
    if mode in ("2d_fixed_teacher", "2d_hybrid_teacher"):
        teacher = ElasticProgres().to(device)
        teacher.load_state_dict(load_weights(), strict=True)
        teacher.requires_grad_(False)
        teacher.eval()
        teacher_initial = {k: v.detach().cpu().clone() for k, v in teacher.state_dict().items()}
    # Reset after teacher construction so teacher allocation cannot change batch/noise RNG.
    seed_all(args.seed)
    rng = random.Random(args.seed)
    by_family = defaultdict(list)
    for domid in manifest["train_ids"]:
        by_family[manifest["families"][domid]].append(domid)
    families = sorted(by_family)
    settings = training_settings(mode, args.early_depth)
    exits = tuple(sorted({depth for depth, _ in settings}))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-16)
    model.train()
    log = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device); start = time.perf_counter()
    evaluation_seconds = 0.0
    seen_domains, seen_families = set(), set()
    batch_trace = hashlib.sha256()
    for step in range(1, args.steps + 1):
        selected_families = rng.sample(families, 4)
        ids = [d for family in selected_families for d in rng.sample(sorted(by_family[family]), 3)]
        seen_domains.update(ids)
        seen_families.update(selected_families)
        batch_trace.update(("\n".join(ids) + "\n").encode("utf-8"))
        labels = torch.tensor([i for i in range(4) for _ in range(3)], device=device)
        # Independent coordinate noise, shared across the four outputs within each step.
        batch_graphs = [coords_to_graph(coords[d] + torch.randn_like(coords[d]) * args.noise) for d in ids]
        batch = collate(batch_graphs, device)
        if mode == "2d_hybrid_teacher":
            # Teacher first frees temporary activations before the student graph is retained.
            with torch.no_grad():
                target = embedding(teacher(batch, (6,))[6], 128)
        raw = model(batch, exits)
        zs = {(depth, dim): embedding(raw[depth], dim) for depth, dim in settings}
        losses = {f"{depth}_{dim}": supervised_contrastive(zs[depth, dim], labels) for depth, dim in settings}
        task = torch.stack(list(losses.values())).mean()
        shallow_task_weight = getattr(args, "shallow_task_weight", 1.0)
        if mode == "2d_hybrid_teacher" and shallow_task_weight != 1.0:
            unweighted_task = task
            task = shallow_weighted_task_loss(losses, args.early_depth, shallow_task_weight)
        alignment = task.new_zeros(())
        if mode == "2d_kl":
            alignment = sum(relation_alignment(zs[args.early_depth, d], zs[6, d], args.alignment_temperature)
                            for d in [32, 128]) / 2
        weight = args.alignment_weight if mode == "2d_kl" else 0.0
        loss = task + weight * alignment
        distillation = task.new_zeros(())
        direct = task.new_zeros(())
        if mode == "2d_fixed_teacher":
            with torch.no_grad():
                target = embedding(teacher(batch, (6,))[6], 128)
            distillation = torch.stack([relation_alignment(z, target, args.distillation_temperature)
                                        for z in zs.values()]).mean()
            loss = loss + args.distillation_weight * distillation
        elif mode == "2d_hybrid_teacher":
            direct = direct_embedding_alignment(zs[6, 128], target)
            distillation = torch.stack([relation_alignment(zs[args.early_depth, d], target, args.distillation_temperature)
                                        for d in (128, 32)]).mean()
            loss = loss + args.direct_weight * direct + args.distillation_weight * distillation
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        entry = {"step": step, "loss": loss.item(), "gradient_norm": grad_norm.item(),
                 "alignment_loss": alignment.item(), "task_loss": task.item(),
                 "weighted_alignment_loss": weight * alignment.item(),
                 **{key: val.item() for key, val in losses.items()}}
        if teacher is not None:
            entry.update({"distillation_loss": distillation.item(),
                          "weighted_distillation_loss": args.distillation_weight * distillation.item()})
        if mode == "2d_hybrid_teacher":
            entry.update({"direct_loss": direct.item(), "weighted_direct_loss": args.direct_weight * direct.item()})
            if shallow_task_weight != 1.0:
                entry.update({"unweighted_task_loss": unweighted_task.item(),
                              "shallow_task_weight": shallow_task_weight})
        log.append(entry)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(f"{mode} step {step}/{args.steps} loss={loss.item():.4f} KL={alignment.item():.4f}", flush=True)
            save_json(out_dir / f"training_{mode}.json", log)
            save_json(out_dir / f"progress_{mode}.json", {"step": step, "target_steps": args.steps,
                      "seen_domains": len(seen_domains), "seen_families": len(seen_families)})
        if step in args.eval_at:
            sync(device)
            eval_start = time.perf_counter()
            save_checkpoint(model, mode, step, args, out_dir / f"checkpoint_{mode}_step{step}.pt")
            if evaluate_checkpoint:
                evaluate_checkpoint(model, mode, step)
            model.train()
            sync(device)
            evaluation_seconds += time.perf_counter() - eval_start
    sync(device)
    seconds = time.perf_counter() - start - evaluation_seconds
    save_checkpoint(model, mode, args.steps, args, out_dir / f"checkpoint_{mode}.pt")
    if teacher is not None:
        teacher_unchanged = all(torch.equal(v.detach().cpu(), teacher_initial[k]) for k, v in teacher.state_dict().items())
        teacher_frozen = all(not p.requires_grad and p.grad is None for p in teacher.parameters())
        assert teacher_unchanged and teacher_frozen and not teacher.training
        save_json(out_dir / "teacher_audit.json", {"weights_unchanged": teacher_unchanged,
                  "all_parameters_frozen_and_no_gradients": teacher_frozen, "eval_mode": not teacher.training,
                  "checkpoint_sha256": hashlib.sha256((ROOT / "models/progres_pretrained.pt").read_bytes()).hexdigest(),
                  "settings": settings, "weight": args.distillation_weight, "temperature": args.distillation_temperature,
                  "loss_first_5_mean": statistics.mean(x["distillation_loss"] for x in log[:5]),
                  "loss_last_5_mean": statistics.mean(x["distillation_loss"] for x in log[-5:]),
                  **({"direct_weight": args.direct_weight, "direct_setting": (6, 128),
                      "shallow_task_weight": getattr(args, "shallow_task_weight", 1.0),
                      "relation_settings": [(args.early_depth, 128), (args.early_depth, 32)],
                      "direct_first_5_mean": statistics.mean(x["direct_loss"] for x in log[:5]),
                      "direct_last_5_mean": statistics.mean(x["direct_loss"] for x in log[-5:])}
                     if mode == "2d_hybrid_teacher" else {})})
    return {"mode": mode, "steps": args.steps, "seconds": seconds,
            "seconds_per_step": seconds / args.steps,
            "intermediate_evaluation_seconds": evaluation_seconds,
            "seen_domains": len(seen_domains), "seen_families": len(seen_families),
            "batch_id_trace_sha256": batch_trace.hexdigest(),
            "cpu_rng_end_sha256": hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            "loss_first_5_mean": statistics.mean(x["loss"] for x in log[:5]),
            "loss_last_5_mean": statistics.mean(x["loss"] for x in log[-5:]),
            "alignment_first_5_mean": statistics.mean(x["alignment_loss"] for x in log[:5]),
            "alignment_last_5_mean": statistics.mean(x["alignment_loss"] for x in log[-5:]),
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--early-depth", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--batch-size", type=int, default=8, help="evaluation batch size; training always 4 families x 3 domains")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--noise", type=float, default=1.0)
    parser.add_argument("--alignment-weight", type=float, default=0.0)
    parser.add_argument("--alignment-temperature", type=float, default=0.1)
    parser.add_argument("--distillation-weight", type=float, default=1.0)
    parser.add_argument("--distillation-temperature", type=float, default=0.1)
    parser.add_argument("--direct-weight", type=float, default=1.0)
    parser.add_argument("--shallow-task-weight", type=float, default=1.0)
    parser.add_argument("--separate-early-head", action="store_true")
    parser.add_argument("--modes", nargs="+", choices=["continued_full", "dedicated_early32", "mrl", "2d_task_only", "2d_kl", "2d_fixed_teacher", "2d_hybrid_teacher"],
                        default=["continued_full", "mrl", "2d_task_only"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--name", default="pilot_001")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--manifest", default="data/toy_manifest.json", help="Path relative to the project folder")
    parser.add_argument("--eval-at", type=int, nargs="*", default=[], help="Intermediate update budgets to evaluate")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--previous-toy-reference", action="store_true", help="Also evaluate the old 300-update joint checkpoint on the new dataset")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    if args.log_every < 1 or any(s < 1 or s >= args.steps for s in args.eval_at):
        parser.error("log-every must be positive; eval-at updates must be between 1 and steps-1")
    if args.alignment_temperature <= 0 or args.alignment_weight < 0:
        parser.error("alignment-temperature must be positive and alignment-weight nonnegative")
    if args.distillation_temperature <= 0 or args.distillation_weight < 0:
        parser.error("distillation-temperature must be positive and distillation-weight nonnegative")
    if args.direct_weight < 0:
        parser.error("direct-weight must be nonnegative")
    if not np.isfinite(args.shallow_task_weight) or args.shallow_task_weight <= 0:
        parser.error("shallow-task-weight must be finite and positive")
    if args.shallow_task_weight != 1.0 and any(m != "2d_hybrid_teacher" for m in args.modes):
        parser.error("non-default shallow-task-weight is supported only in 2d_hybrid_teacher mode")
    if args.separate_early_head and any(m != "2d_hybrid_teacher" for m in args.modes):
        parser.error("separate-early-head is supported only in 2d_hybrid_teacher mode")
    if ("2d_kl" in args.modes) != (args.alignment_weight > 0):
        parser.error("Use a positive alignment-weight with mode 2d_kl; other modes ignore this weight")
    if len(set(args.modes)) != len(args.modes):
        parser.error("modes must be unique")
    out_dir = ROOT / "runs" / args.name
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    seed_all(args.seed)
    device = torch.device(args.device)
    manifest_path = (ROOT / args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    args.manifest_sha256 = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "args": vars(args), "manifest_counts": manifest["counts"],
           "manifest_sha256": args.manifest_sha256,
           "precision": "float32, TF32 disabled", "cpu_threads": torch.get_num_threads()}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        (torch.ones(8, 8, device=device) @ torch.ones(8, 8, device=device)).sum().item()
    save_json(out_dir / "environment.json", env)
    print(json.dumps(env, ensure_ascii=False), flush=True)
    coords, graphs = {}, {}
    t0 = time.perf_counter()
    for domid in manifest["families"]:
        coords[domid] = torch.tensor(np.loadtxt(ROOT / "data/coords" / domid), dtype=torch.float32)
        graphs[domid] = coords_to_graph(coords[domid])
    state = load_weights()
    checks = correctness_checks(state, graphs, args.early_depth)
    checks["coordinate_loading_and_graph_build_seconds"] = time.perf_counter() - t0
    save_json(out_dir / "checks.json", checks)
    print("Correctness checks passed:", checks, flush=True)
    model = ElasticProgres()
    model.load_state_dict(state, strict=True)
    if args.separate_early_head:
        model.enable_separate_head(args.early_depth)
    params = sum(p.numel() for p in model.parameters())
    full_params = sum(v.numel() for v in state.values())
    env.update({"parameters_full": full_params, "parameters_student": params,
                "parameters_added_early_head": params - full_params,
                "weights_bytes_fp32": params * 4,
                "released_checkpoint_bytes": (ROOT / "models/progres_pretrained.pt").stat().st_size})
    save_json(out_dir / "environment.json", env)
    print(f"Student: {params:,} parameters ({full_params:,} in full path), {params*4/1e6:.2f} MB float32 parameters", flush=True)
    model.to(device)
    results = evaluate(model, manifest, graphs, device, args.batch_size, "pretrained_no_training", out_dir, args.early_depth)
    save_json(out_dir / "metrics.json", results)
    if args.previous_toy_reference:
        previous = torch.load(ROOT / "runs/pilot_002/checkpoint_2d_task_only.pt", map_location="cpu", weights_only=True)
        model.load_released_state(previous["model"])
        results += evaluate(model, manifest, graphs, device, args.batch_size, "previous_toy_2d_300", out_dir, args.early_depth)
        save_json(out_dir / "metrics.json", results)
    resources = []
    if not args.baseline_only:
        def evaluate_checkpoint(current_model, mode, step):
            results.extend(evaluate(current_model, manifest, graphs, device, args.batch_size,
                                    f"{mode}_step{step}", out_dir, args.early_depth))
            save_json(out_dir / "metrics.json", results)
        for mode in args.modes:
            model.load_released_state(state)
            resource = train(model, mode, manifest, coords, graphs, args, device, out_dir, evaluate_checkpoint)
            resources.append(resource)
            save_json(out_dir / "training_resources.json", resources)
            results += evaluate(model, manifest, graphs, device, args.batch_size, mode, out_dir, args.early_depth)
            save_json(out_dir / "metrics.json", results)
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys()); writer.writeheader(); writer.writerows(results)
    save_json(out_dir / "completion.json", {"status": "complete", "validation_only": True,
              "test_queries_used": 0, "settings": settings_for(args.early_depth), "early_depth": args.early_depth,
              "training_resources": resources,
              "manifest_sha256": args.manifest_sha256, "steps": args.steps, "eval_at": args.eval_at,
              "modes": args.modes, "alignment_weight": args.alignment_weight,
              "alignment_temperature": args.alignment_temperature})
    print("Completed:", out_dir, flush=True)


if __name__ == "__main__":
    main()

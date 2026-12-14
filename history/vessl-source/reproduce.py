"""Portable handoff commands. No training runs unless the train subcommand is used."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics

ROOT = Path(__file__).resolve().parent
SEEDS = [42, 43, 44, 45, 46]
OUTPUTS = [(6, 128), (6, 32), (3, 128), (3, 32)]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def catalog():
    return read(ROOT / 'manifests/checkpoints.json')


def new_output(value):
    p = Path(value)
    p = p if p.is_absolute() else ROOT / p
    p.mkdir(parents=True, exist_ok=False)
    return p


def csvout(path, rows):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(archives=False):
    entries = read(ROOT / 'manifests/package_files.json')
    bad = [name for name, sha in entries.items()
           if not (ROOT / name).is_file() or digest(ROOT / name) != sha]
    if archives:
        for line in (ROOT / 'release-assets/SHA256SUMS.txt').read_text().splitlines():
            sha, name = line.split('  ', 1)
            if not (ROOT / 'release-assets' / name).is_file() or digest(ROOT / 'release-assets' / name) != sha:
                bad.append('release-assets/' + name)
    if bad:
        raise SystemExit('Missing/changed files. Extract all release assets first:\n' + '\n'.join(bad[:20]))
    print(f'PASS: {len(entries)} package files' + (' and release archives' if archives else ''))


def summarize(args):
    """Independent CSV aggregation, deliberately requiring only the standard library."""
    mf = read(ROOT / 'data/scale_manifest.json')
    queries = mf['validation_query_ids']
    expected = read(ROOT / 'docs/goals/summary.json')
    core = [v for v in catalog() if v['group'] == 'core']
    quality = []
    max_error = 0.
    for model in core:
        path = (Path(args.evaluations) / model['id'] / ('queries_' + model['mode'] + '.csv')) if args.evaluations else ROOT / model['queries']
        if not path.is_absolute():
            path = ROOT / path
        with path.open(encoding='utf-8-sig', newline='') as f:
            records = list(csv.DictReader(f))
        for depth, dim in OUTPUTS:
            row = dict(alias=model['alias'], seed=model['seed'], depth=depth, dimension=dim)
            ref = next(v for v in expected['quality'] if all(v[k] == row[k] for k in row))
            for k in [10, 100]:
                rr = [v for v in records if (int(v['depth']), int(v['dimension']), int(v['k'])) == (depth, dim, k)]
                assert [v['query'] for v in rr] == queries, (model['id'], depth, dim, k)
                assert all(v['family'] == mf['families'][v['query']] for v in rr)
                result = statistics.mean(float(v['recall']) for v in rr) * 100
                row[f'recall@{k}'] = result
                max_error = max(max_error, abs(result - ref[f'recall@{k}']))
            quality.append(row)
    def val(alias, seed, d, dim, k):
        return next(v[f'recall@{k}'] for v in quality if (v['alias'], v['seed'], v['depth'], v['dimension']) == (alias, seed, d, dim))
    tables = {}
    for goal in ['goal1', 'goal2']:
        rows = []
        for d, dim in OUTPUTS:
            for k in [10, 100]:
                alias = f'd{d}_{dim}' if goal == 'goal1' else 'd6_128'
                a = [val(alias, s, d, dim, k) for s in SEEDS]
                b = [val('two_d', s, d, dim, k) for s in SEEDS]
                delta = [y - x for x, y in zip(a, b)]
                mean, sd = statistics.mean(delta), statistics.stdev(delta)
                margin = 2.7764451051977987 * sd / math.sqrt(5)
                rows.append(dict(depth=d, dimension=dim, k=k, reference=alias,
                    reference_mean=statistics.mean(a), reference_sd=statistics.stdev(a),
                    two_d_mean=statistics.mean(b), two_d_sd=statistics.stdev(b),
                    difference_pp=mean, difference_sd_pp=sd, ci95_low=mean-margin,
                    ci95_high=mean+margin, n=5))
        tables[goal] = rows
    if not args.evaluations:
        # Historical macro was reduced in FP32; this is a double-precision reaggregation.
        assert max_error < 1e-4, max_error
    out = new_output(args.out)
    for goal, rows in tables.items():
        csvout(out / (goal + '.csv'), rows)
    save(out / 'summary.json', dict(tables=tables, quality=quality,
        max_difference_from_historical_pp=max_error, test_queries_used=0,
        source='new evaluation' if args.evaluations else 'archived per-query CSVs',
        note='mean/sample SD over 5 training seeds; reused validation; no new inference in summarize'))
    print(f'PASS: 25 models, 100 output rows, max historical macro difference {max_error:.9g} pp; {out}')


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
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; use --device cpu or install the pinned CUDA build.')
    return torch, p, ElasticProgres, DeepHeadProgres, dev


def load_graphs(mf):
    import numpy as np
    import torch
    from upstream_core import coords_to_graph
    coords = {sid: torch.tensor(np.loadtxt(ROOT / 'data/coords' / sid), dtype=torch.float32) for sid in mf['families']}
    return coords, {sid: coords_to_graph(x) for sid, x in coords.items()}


def get_model(record, device):
    import torch
    from model import ElasticProgres
    from deep_head import DeepHeadProgres
    path = ROOT / record['path']
    assert digest(path) == record['sha256'], record['id']
    ck = torch.load(path, map_location='cpu', weights_only=True)
    cls = DeepHeadProgres if ck.get('independent_deep_head_depth') == 6 else ElasticProgres
    return cls.from_checkpoint(ck).to(device).eval()


def evaluate(args):
    torch, p, *_ , device = runtime(args.device)
    rows = catalog()
    selected = [r for r in rows if r['group'] == 'core'] if args.model == 'all-core' else [r for r in rows if r['id'] == args.model]
    if not selected:
        raise SystemExit('Unknown checkpoint id; run python reproduce.py list')
    mf = read(ROOT / 'data/scale_manifest.json')
    if args.smoke:
        mf['validation_query_ids'] = mf['validation_query_ids'][:4]
        ids = mf['gallery_ids'][:64]
        for q in mf['validation_query_ids']:
            ids += [next(g for g in mf['gallery_ids'] if mf['families'][g] == mf['families'][q])]
        mf['gallery_ids'] = list(dict.fromkeys(ids))
        wanted = set(mf['validation_query_ids']) | set(mf['gallery_ids'])
        mf['families'] = {k: v for k, v in mf['families'].items() if k in wanted}
    _, graphs = load_graphs(mf)
    out = new_output(args.out)
    for record in selected:
        folder = out / record['id'] if args.model == 'all-core' else out
        folder.mkdir(exist_ok=True)
        model = get_model(record, device)
        metrics = p.evaluate(model, mf, graphs, device, 8, record['mode'], folder, 3)
        save(folder / 'metrics.json', metrics)
        save(folder / 'evaluation.json', dict(model=record['id'], checkpoint_sha256=record['sha256'],
            device=str(device), torch=torch.__version__, precision='FP32/TF32off', batch_size=8,
            query_count=len(mf['validation_query_ids']), gallery_count=len(mf['gallery_ids']),
            smoke=args.smoke, test_queries_used=0))
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def train(args):
    """New runs only: unmodified native train function or archived native KD function."""
    torch, p, Elastic, Deep, device = runtime(args.device)
    mf = read(ROOT / 'data/scale_manifest.json')
    coords, graphs = load_graphs(mf)
    core = [r for r in catalog() if r['group'] == 'core']
    selected = core if args.model == 'all-core' else [dict(alias=args.model, seed=args.seed)]
    out = new_output(args.out)
    for case in selected:
        alias, seed = case['alias'], case['seed']
        record = next((r for r in core if r['alias'] == alias and r['seed'] == seed), None)
        settings = OUTPUTS if alias == 'kd' else [tuple(x) for x in record['training_settings']]
        mode = 'share_kd' if alias == 'kd' else record['mode']
        folder = out / case['id'] if args.model == 'all-core' else out
        folder.mkdir(exist_ok=True)
        state = p.load_weights()
        model = (Deep() if alias == 'kd' else Elastic()).to(device)
        model.load_released_state(state)
        a = argparse.Namespace(seed=seed, steps=args.steps, lr=1e-5, early_depth=3,
            noise=1., log_every=100, eval_at=[], alignment_weight=0., alignment_temperature=.1,
            distillation_weight=0., distillation_temperature=.1, direct_weight=0.,
            shallow_task_weight=1., manifest_sha256=digest(ROOT / 'data/scale_manifest.json'),
            specialist_distill_weight=args.alpha, teacher_seed=seed, deep_multiplier=2)
        previous = p.training_settings
        p.training_settings = lambda name, depth: settings if name == mode else previous(name, depth)
        try:
            trainer = p.train
            if alias == 'kd':
                teacher_record = next(r for r in core if r['alias'] == 'd6_32' and r['seed'] == seed)
                def teacher_loader(teacher_seed, dev):
                    assert teacher_seed == seed
                    teacher = get_model(teacher_record, dev)
                    teacher.requires_grad_(False)
                    return teacher
                def teacher_audit(teacher, initial, arg, output):
                    if teacher is None:
                        return
                    assert all(torch.equal(v.detach().cpu(), initial[k]) for k, v in teacher.state_dict().items())
                    assert all(not v.requires_grad and v.grad is None for v in teacher.parameters()) and not teacher.training
                    save(output / 'specialist_teacher_audit.json', dict(frozen=True, unchanged=True,
                        teacher_sha256=teacher_record['sha256'], weight=arg.specialist_distill_weight))
                def checkpoint(model, name, step, arg, path):
                    p.save_checkpoint(model, name, step, arg, path)
                    ck = torch.load(path, map_location='cpu', weights_only=True)
                    ck.update(independent_deep_head_depth=6, deep_loss_multiplier=2,
                        loss_coefficients={'6_128':.5,'6_32':.5,'3_128':.25,'3_32':.25},
                        specialist_distillation=dict(weight=arg.specialist_distill_weight,
                            teacher_seed=seed, teacher_sha256=teacher_record['sha256'], teacher_frozen=True), test_queries_used=0)
                    torch.save(ck, path)
                namespace = dict(vars(p))
                namespace.update(_load_specialist_teacher=teacher_loader,
                    _audit_specialist_teacher=teacher_audit, save_checkpoint=checkpoint)
                source = (ROOT / 'runtime/kd_train_source.py').read_text(encoding='utf-8')
                exec(compile(source, '<archived-native-kd-train>', 'exec'), namespace)
                trainer = namespace['train']
            save(folder / 'environment.json', dict(args=vars(a), alias=alias, device=str(device),
                torch=torch.__version__, initial_sha256=digest(ROOT/'models/progres_pretrained.pt'),
                training_settings=settings, test_queries_used=0))
            resources = trainer(model, mode, mf, coords, graphs, a, device, folder)
            save(folder / 'training_resources.json', [resources])
            save(folder / 'metrics.json', p.evaluate(model, mf, graphs, device, 8, mode, folder, 3))
            save(folder / 'completion.json', dict(state='complete', steps=args.steps, seed=seed,
                test_queries_used=0, smoke_training=args.steps != 3000))
        finally:
            p.training_settings = previous
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    v = sub.add_parser('verify'); v.add_argument('--archives', action='store_true')
    sub.add_parser('list')
    s = sub.add_parser('summarize'); s.add_argument('--out', default='reproduced/recorded'); s.add_argument('--evaluations')
    e = sub.add_parser('evaluate'); e.add_argument('--model', required=True); e.add_argument('--device', choices=['cpu','cuda'], default='cpu'); e.add_argument('--out', required=True); e.add_argument('--smoke', action='store_true')
    t = sub.add_parser('train'); t.add_argument('--model', choices=['all-core','d6_128','d6_32','d3_128','d3_32','two_d','kd'], required=True); t.add_argument('--seed', type=int, choices=SEEDS, default=42); t.add_argument('--device', choices=['cpu','cuda'], default='cpu'); t.add_argument('--out', required=True); t.add_argument('--steps', type=int, default=3000); t.add_argument('--alpha', type=float, default=.65)
    a = ap.parse_args()
    if a.command == 'verify': verify(a.archives)
    elif a.command == 'list':
        for v in catalog(): print(v['id'], v['group'], v['training_settings'])
    elif a.command == 'summarize': summarize(a)
    elif a.command == 'evaluate': evaluate(a)
    else:
        if a.steps < 1 or not 0 <= a.alpha <= 1: ap.error('steps>=1; alpha between 0 and 1 required')
        train(a)


if __name__ == '__main__':
    main()

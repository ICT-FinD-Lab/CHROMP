"""Train or measure one study. No reference scores are read."""
import argparse
import json
from pathlib import Path
import sys

from .protocol import COHORTS, ROOT, STUDIES, check, fingerprint, jobs, name, save


def run(study, graph, device, smoke, job):
    if study == 'fixed':
        from .fixed import fixed
        return fixed(graph, device, smoke)
    if study == 'timing':
        from .partitions import timing
        return timing(graph, smoke)
    if study == 'tradeoff':
        from .encoders import tradeoff
        return tradeoff(graph, device, smoke, job['sigma'])
    if job['cohort'] == 'readouts':
        from .readouts import readouts
        return readouts(graph, device, smoke, job['seed'])
    from .gap import gap
    return gap(graph, device, smoke, job['cohort'], job['seed'])


def select_jobs(args):
    filters = {key: getattr(args, key) for key in ('dataset', 'cohort', 'sigma', 'seed')
               if getattr(args, key) is not None}
    return [job for job in jobs(args.study, args.smoke) if filters.items() <= job.items()]


def execute(args, plan):
    import torch
    from .graphs import config, load_graph, tiny_graph

    device = 'cpu' if args.device == 'cpu' else f'cuda:{args.device}'
    if device != 'cpu':
        if not torch.cuda.is_available() or int(args.device) >= torch.cuda.device_count():
            raise ValueError('Requested CUDA device is unavailable')
        torch.cuda.set_device(int(args.device))
    torch.set_num_threads(1 if args.study == 'timing' else 2)
    meta = dict(study=args.study, smoke=args.smoke, device=device, torch=str(torch.__version__),
                source_sha256=fingerprint())
    if not args.smoke:
        meta['data_dir'] = str(args.data_dir.resolve())
    folder = args.output
    if folder.resolve().is_relative_to((ROOT / 'reference').resolve()):
        raise ValueError('Keep generated measurements outside reference/')
    header = folder / 'study.json'
    if folder.exists():
        if not args.resume:
            raise FileExistsError(f'{folder} exists. Use --resume to check and reuse complete jobs.')
        if json.loads(header.read_text(encoding='utf-8')) != meta:
            raise ValueError('Study, smoke flag, device, library or source changed. Use a new directory.')
    else:
        folder.mkdir(parents=True, exist_ok=False)
        with header.open('x', encoding='utf-8') as f:
            json.dump(meta, f, indent=2)
            f.write('\n')

    graph = None
    for number, job in enumerate(plan, start=1):
        target = folder / name(job)
        tag = f'[{number}/{len(plan)}] {target.name}'
        record = dict(**meta, job=job)
        if target.exists():
            check(target, record)
            print(f'{tag} verified')
            continue
        print(f'{tag} running', flush=True)
        dataset = job['dataset']
        if graph is None or graph.name != dataset:
            graph = None
            if args.smoke:
                graph = tiny_graph(dataset)
            else:
                seed = config('gcn_sweep')[dataset]['seed'] if args.study == 'tradeoff' else 123
                graph = load_graph(dataset, args.data_dir, seed, gap=args.study == 'gap')
        save(target, record, run(args.study, graph, device, args.smoke, job))
        print(f'{tag} complete', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study', choices=STUDIES)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--output', type=Path, help='new study directory (default runs/<study>)')
    p.add_argument('--device', default='cpu', help='cpu or CUDA device index')
    p.add_argument('--dataset', help='one dataset from the study')
    p.add_argument('--sigma', type=float, help='one Figure 7 noise scale (tradeoff only)')
    p.add_argument('--cohort', choices=COHORTS, help='one GAP cohort')
    p.add_argument('--seed', type=int, help='one GAP seed')
    p.add_argument('--dry-run', action='store_true', help='print jobs only, no downloads or writes')
    p.add_argument('--smoke', action='store_true', help='use a synthetic CPU fixture and short schedules')
    p.add_argument('--resume', action='store_true', help='validate and skip complete jobs in this directory')
    args = p.parse_args()
    if args.device != 'cpu' and (not args.device.isdecimal() or args.study == 'timing' or args.smoke):
        p.error('Use cpu for timings and smoke tests, or specify a CUDA index for training.')
    if args.output is None:
        args.output = ROOT / 'runs' / (args.study + ('-smoke' if args.smoke else ''))
    plan = select_jobs(args)
    if not plan:
        p.error('No jobs match these filters. Inspect the unfiltered plan with --dry-run.')
    if args.dry_run:
        print(json.dumps(dict(study=args.study, smoke=args.smoke, jobs=plan), indent=2))
        return
    try:
        execute(args, plan)
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()

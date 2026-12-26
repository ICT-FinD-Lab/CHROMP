"""Train and evaluate USP, GRASP, or CHROMP on a benchmark graph."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from run_protocol import canonical_method, protocol_digest

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_plan(args):
    adaptive = getattr(args, 'adaptive', False)
    replication = getattr(args, 'replication', False)
    variant = getattr(args, 'variant', 'selected')
    paired = adaptive or replication
    profile_name = getattr(args, 'profile', None) or ('original' if paired else 'uniform')
    if paired and (profile_name != 'original' or (adaptive and replication)):
        raise ValueError('Use one paired study at a time with the original normalization settings.')
    if replication and (args.dataset == 'ogbn-arxiv' or args.sigma != 1 or args.seed not in range(5)):
        raise ValueError('Table S-V covers the eight smaller graphs at sigma 1 with seeds 0-4.')
    profile_file = ROOT / 'configs' / ('original_main_table.json' if profile_name == 'original' else 'main_table.json')
    profiles = json.loads(profile_file.read_text(encoding='utf-8'))
    profile = profiles[args.dataset][args.backbone]
    if not math.isfinite(args.sigma) or args.sigma < 0:
        raise ValueError('sigma must be finite and nonnegative')
    if args.seed < 0:
        raise ValueError('seed must be nonnegative')
    alpha = getattr(args, 'alpha', None)
    if replication and alpha not in (None, 1, .75, .5):
        raise ValueError('Table S-V uses CHROMP at alpha 1, 0.75, or 0.5. Use --method USP for independent noise.')
    if alpha is not None:
        if canonical_method(args.method) != 'CHROMP' or args.sigma == 0:
            raise ValueError('--alpha requires CHROMP with positive sigma')
        if not 0 <= alpha <= 1:
            raise ValueError('--alpha must be in [0, 1]')
    if args.sigma == 0:
        method = 'CLEAN'
    else:
        if args.method == 'CLEAN':
            raise ValueError('CLEAN requires --sigma 0')
        method = 'USP' if alpha == 0 else canonical_method(args.method)
    partial = alpha is not None and 0 < alpha < 1
    if variant != 'selected':
        if paired or method != 'CHROMP' or partial:
            raise ValueError('Grouping controls require pure CHROMP and all-pairs evaluation.')
        if (variant == 'initial') != (args.dataset == 'ogbn-arxiv'):
            raise ValueError('Use initial on ogbn-arxiv and conservative or random on the eight smaller graphs.')
    backend = 'blockwise_exact' if args.dataset == 'ogbn-arxiv' else 'dense_exact'
    if adaptive:
        backend = 'adaptive'
    if replication:
        backend = 'replication'
    run_id = f'{args.dataset}_{args.backbone}_{method}_sigma{args.sigma:g}_seed{args.seed}'
    if partial:
        run_id += f'_alpha{alpha}'
    if paired:
        run_id += '_' + backend
    else:
        run_id += '_' + profile_name
        if variant != 'selected':
            run_id += '_' + variant
    if args.smoke:
        run_id += '_smoke'
    work = args.output.resolve()/run_id
    command = ['--model','MPNN','--dataset',args.dataset,'--gnn',args.backbone,
               '--data_dir',args.data_dir.resolve().as_posix()+'/',
               '--device', '0','--runs','1','--seed',str(args.seed),'--save_model',
               '--defence_sigma',str(args.sigma),'--defence_p','0.7' if method=='GRASP' else '0.0',
               '--defence_k','1.5','--defence_limit','--defence_stage_train','--defence_stage_test',
               '--attack_pair_samples', '200000' if paired else '0',
               '--attack_node_scope', 'selector_all' if paired else 'all']
    if args.device == 'cpu': command.append('--cpu')
    elif not args.device.isdecimal(): raise ValueError('device must be a GPU index or cpu')
    for key,value in profile.items():
        if key=='epochs' and args.smoke: value=2
        if isinstance(value,bool):
            if value: command.append('--'+key)
        else: command += ['--'+key,str(value)]
    group = None
    if method=='CHROMP':
        suffix = '' if variant == 'selected' else '_' + variant
        group = args.groups.resolve()/f'{args.dataset}{suffix}.npy'
        if partial:
            command += ['--static_correlated_noise', '--static_correlation_use_group_file',
                        '--correlation_rho', str(alpha)]
        else:
            command.append('--defense_group_noise')
        command += ['--defense_group_algorithm','chromp',
                    '--group_dir',(work/'groups').as_posix()]
    return dict(dataset=args.dataset,backbone=args.backbone,method=method,sigma=args.sigma,seed=args.seed,
                smoke=args.smoke,device=args.device,work_dir=str(work),group_file=str(group) if group else None,
                data_dir=str(args.data_dir.resolve()),epochs=2 if args.smoke else profile['epochs'],
                attack_backend=backend,alpha=(alpha if partial else 1.0) if method=='CHROMP' else None,
                training_args=command,profile=profile,
                normalization=profile_name, variant=variant, profile_file_sha256=sha(profile_file),
                chromp_config_sha256=sha(ROOT/'configs/chromp.json'))


def main():
    profiles=json.loads((ROOT/'configs/main_table.json').read_text(encoding='utf-8'))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=sorted(profiles), default='cora')
    p.add_argument('--backbone',choices=['gcn','gat'],default='gcn')
    p.add_argument('--method', type=canonical_method, choices=['USP','GRASP','CHROMP','CLEAN'],
                   metavar='{USP,GRASP,CHROMP,CLEAN}', default='CHROMP', help='Default: CHROMP')
    p.add_argument('--alpha', type=float, help='CHROMP shared variance fraction (default 1, 0 gives USP)')
    study = p.add_mutually_exclusive_group()
    study.add_argument('--adaptive', action='store_true', help='Table VII and S-IV, original profiles')
    study.add_argument('--replication', action='store_true', help='Independent Table S-V study, original profiles')
    p.add_argument('--profile', choices=['uniform', 'original'],
                   help='Default: uniform for all-pairs runs, original for the two paired studies')
    p.add_argument('--variant', choices=['selected', 'conservative', 'random', 'initial'], default='selected',
                   help='CHROMP grouping for all-pairs runs')
    p.add_argument('--sigma',type=float,default=1.)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--device',default='0',help='CUDA device index, or cpu')
    p.add_argument('--data-dir',type=Path,default=ROOT/'data')
    p.add_argument('--groups',type=Path,default=ROOT/'assets/groups')
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    p.add_argument('--smoke',action='store_true',help='Two-epoch environment check, excluded from result summaries')
    p.add_argument('--dry-run',action='store_true',help='Print resolved parameters; no training/downloads')
    a=p.parse_args()
    try: plan=make_plan(a)
    except ValueError as e: p.error(str(e))
    if a.dry_run:
        print(json.dumps(plan,indent=2)); return
    if a.output.resolve().is_relative_to((ROOT / 'reference').resolve()):
        p.error('Keep generated runs outside reference/')
    if plan['group_file'] and not Path(plan['group_file']).is_file():
        p.error(f"Missing partition: {plan['group_file']}. Check --groups and --variant.")
    work=Path(plan['work_dir'])
    if work.exists():
        p.error(f'Run directory already exists; choose a different --output. Not overwriting: {work}')
    # Fixed paper splits are copied only when absent; a different split is an error.
    split=ROOT/f'assets/splits/{a.dataset}_split.npz'
    if split.is_file():
        plan['fixed_split_sha256'] = sha(split)
        dest=a.data_dir/split.name
        if dest.exists() and sha(dest)!=sha(split):
            p.error(f'Existing split differs from packaged split: {dest}')
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists(): shutil.copyfile(split,dest)
    work.mkdir(parents=True,exist_ok=False)
    plan['started_at_unix']=time.time()
    if plan['group_file']: plan['group_sha256']=sha(plan['group_file'])
    code_files = [
        *ROOT.glob('*.py'),
        *(ROOT / 'coloring').rglob('*.py'),
        *(ROOT / 'diagnostics').rglob('*.py'),
        ROOT / 'scripts' / 'run_entry.py',
    ]
    plan['code_sha256']={f.relative_to(ROOT).as_posix():sha(f) for f in sorted(code_files)}
    plan['protocol_sha256'] = protocol_digest(plan)
    launch=work/'launch.json'
    launch.write_text(json.dumps(plan,indent=2)+'\n',encoding='utf-8')
    env=os.environ.copy()
    # Use the settings recorded for this run.
    for key in list(env):
        if key.startswith(('GRASP_','CAMPAIGN_')): env.pop(key)
    threads = '2' if a.replication else '8'
    env.update(PYTHONHASHSEED='0',PYTHONIOENCODING='utf-8',MPLBACKEND='Agg',
               GRASP_NORMALIZATION_PROFILE='kdd_table1' if plan['normalization']=='original' else 'uniform_ln',
               OMP_NUM_THREADS=threads,MKL_NUM_THREADS=threads,OPENBLAS_NUM_THREADS=threads)
    env['CUDA_VISIBLE_DEVICES']='' if a.device=='cpu' else a.device
    print(f'Running {plan["dataset"]} / {plan["backbone"]} / {plan["method"]}; log: {work/"train.log"}',flush=True)
    with (work/'train.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,'-u',str(ROOT/'scripts/run_entry.py'),str(launch)],
                              cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT)
    (work/'exit.json').write_text(json.dumps(dict(returncode=result.returncode,finished_at_unix=time.time()))+'\n')
    if result.returncode:
        print((work/'train.log').read_text(encoding='utf-8')[-5000:],file=sys.stderr)
        raise SystemExit(result.returncode)
    output = work / (plan['attack_backend']+'.json' if a.adaptive or a.replication else 'result.json')
    if not output.is_file():
        raise RuntimeError(f'Training returned without {output.name}')
    print(output.read_text(encoding='utf-8'))


if __name__=='__main__': main()

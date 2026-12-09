#!/usr/bin/env python3
"""Run on a second Mac with the same Qwen4 pack. Build ref and candidate ni_run and logit_dump first."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parent
CASES = {
    '1545': ('c3e5420f', '6708091d', 'NI_QSA_MASK_GQA8', 'attn_prefill11m_g8', (8, 16)),
    '1547': ('c3e5420f', 'bd365ca1', 'NI_QSA_SELECT_MASK_OPT', 'qsa_select_mask_words', (4, 8)),
}

def run(out, env, name, args):
    with (out / f'{name}.out').open('w') as stdout, (out / f'{name}.log').open('w') as stderr:
        subprocess.run(args, check=True, env=env, stdout=stdout, stderr=stderr)
    return (out / f'{name}.out').read_text(), (out / f'{name}.log').read_text()

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pr', choices=CASES)
    cli.add_argument('model', type=Path)
    cli.add_argument('reference_build', type=Path, help='Release build directory at c3e5420f')
    cli.add_argument('candidate_build', type=Path, help='Release build at 6708091d (#1545) or bd365ca1 (#1547)')
    cli.add_argument('output', type=Path, help='new directory to retain evidence')
    args = cli.parse_args()
    m, out = args.model.resolve(), args.output.resolve()
    a, b, option, kernel, sizes = CASES[args.pr]
    tokenizer = hashlib.sha256((m / 'tokenizer.json').read_bytes()).hexdigest()
    if tokenizer != (ROOT / 'tokenizer.sha256').read_text().strip():
        cli.error('tokenizer SHA-256 differs from the pack used to generate these token IDs')
    model_index = hashlib.sha256((m / 'model.safetensors.index.json').read_bytes()).hexdigest()
    if model_index != (ROOT / 'model-index.sha256').read_text().strip():
        cli.error('model index SHA-256 differs from the pack used in the PRs')
    builds = {'A': args.reference_build.resolve(), 'B': args.candidate_build.resolve()}
    for folder in builds.values():
        for name in ('ni_run', 'logit_dump'):
            if not os.access(folder / name, os.X_OK):
                cli.error(f'missing executable {folder / name}')
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(('NI_', 'NACE_GPU_', 'KAPITSA_', 'MTL_'))}
    lock = env.get('BENCH_GPU_LOCK') or '/tmp/kapitsa-gpu.lock'
    env['BENCH_GPU_LOCK'] = lock

    def params(arm):
        return dict(env, NI_CHUNK='2048', **{option: str(int(arm == 'B'))})

    def ni(arm, stem, prompt, tokens, reps, profile=False):
        opts = dict(params(arm), NI_LOCK_HELD='1')
        if profile:
            opts['NI_PROFILE'] = '2'
        return run(out, opts, stem, ['lockf', '-k', lock, builds[arm] / 'ni_run', m,
                   '@' + str(ROOT / prompt), str(tokens), '0', '--ignore-eos', '--spec', '0', '--dflash',
                   'none', '--pf-reps', str(reps)])

    info = {'pr': args.pr, 'expected_commits': {'A': a, 'B': b}, 'tokenizer_sha256': tokenizer,
            'model_index_sha256': model_index,
            'chip': subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'], text=True).strip(),
            'ram_bytes': int(subprocess.check_output(['sysctl','-n','hw.memsize'], text=True)),
            'macos': subprocess.check_output(['sw_vers'], text=True).strip()}
    (out / 'setup.json').write_text(json.dumps(info, indent=2) + '\n')
    for size in sizes:
        legs = []
        for n, arm in enumerate('ABAB', 1):
            _, log = ni(arm, f'{size}k-{n}-{arm}', f'{size}k.ids', 1, 4)
            rows = re.findall(r'^prefill rep \d+: (\d+) tok in ([\d.]+) ms', log, re.M)
            if len(rows) != 4 or any(int(tokens) != size * 1024 for tokens, _ in rows):
                raise ValueError(f'missing prefill samples for {size}k leg {n}')
            ms = [float(t) for _, t in rows]
            leg = {'arm': arm, 'samples_ms': ms, 'warm_tok_s': size*1024000/statistics.median(ms[1:])}
            legs.append(leg)
        rates = {arm: size*1024000/statistics.median([ms for leg in legs if leg['arm'] == arm
                                                    for ms in leg['samples_ms'][1:]]) for arm in 'AB'}
        row = {'legs': legs, 'rates': rates, 'gain_pct': 100*(rates['B']/rates['A']-1)}
        (out / f'{size}k.json').write_text(json.dumps(row, indent=2) + '\n')
        print(f'{size}K: {rates["A"]:.1f} -> {rates["B"]:.1f} tok/s ({row["gain_pct"]:+.2f}%)', flush=True)
    _, trace = ni('B', 'profile-B', '8k.ids', 1, 2, profile=True)
    if not re.search(r'^\s*' + re.escape(kernel) + r'/', trace, re.M):
        raise ValueError(f'{kernel} did not dispatch at 8K')
    generated = {}
    for arm in 'AB':
        stdout, _ = ni(arm, f'greedy-{arm}', 'greedy.ids', 256, 1)
        match = re.search(r'^ids:(.*)$', stdout, re.M)
        ids = [int(t) for t in match[1].split()] if match else []
        print(f'{arm}: {len(ids)} tokens, {sum(t in (248044, 248046) for t in ids)} end tokens')
        if len(ids) != 256 or any(t in (248044, 248046) for t in ids):
            raise ValueError(f'invalid greedy output for {arm}')
        generated[arm] = ids
        dataset = ROOT / 'windows' if arm == 'A' else out / 'logits-A'
        run(out, params(arm), f'logits-{arm}', [builds[arm] / 'logit_dump', m, out / f'logits-{arm}',
            '--chunk', '2048', '--paths', 'step,verify', '--from', dataset])
        meta = json.loads((out / f'logits-{arm}' / 'prefill' / 'meta.json').read_text())
        expected = info['expected_commits'][arm]
        if expected not in meta.get('build', ''):
            raise ValueError(f'{arm} logit dump did not come from {expected}')
    for path, count in (('prefill', 5), ('step', 120), ('verify', 120)):
        base = out / 'logits-A' / path
        candidate = out / 'logits-B' / path
        for filename in ('sequences.txt', 'records.txt', 'logits.f32'):
            subprocess.run(['/usr/bin/cmp', base / filename, candidate / filename], check=True)
        if len((base / 'records.txt').read_text().splitlines()) != count or not (base / 'logits.f32').stat().st_size:
            raise ValueError(f'invalid logit rows for {path}')
        print(f'{path}: {count} rows bitwise identical')
    if generated['A'] != generated['B']:
        raise ValueError('greedy tokens diverged')
    print('256 greedy tokens matched')

if __name__ == '__main__':
    main()

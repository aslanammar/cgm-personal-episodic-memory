"""Write the frozen final / LODO / ablation config lists from one base configuration.
usage: py notebooks/make_configs.py '<json base cfg overrides>'"""
import sys, json
from pathlib import Path
OUT = Path(__file__).resolve().parents[1] / 'outputs' / 'configs'
base = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
DS = ['AZT1D', 'BIG_IDEA_LAB', 'Bris-T1D Open', 'CGMacros', 'D1NAMO', 'HUPA-UCM', 'Hall2018', 'ShanghaiT1DM', 'ShanghaiT2DM', 'T1DM-UOM']
final = []
for seed in (42, 123, 2026):
    final.append({**base, 'name': f'pem_s{seed}', 'seed': seed, 'test': True, 'out': 'final'})
    final.append({**base, 'name': f'none_s{seed}', 'mem': 'none', 'seed': seed, 'test': True, 'out': 'final'})
json.dump(final, open(OUT / 'final.json', 'w'), indent=1)
lodo = []
for d in DS:
    tag = d.split()[0].replace('-', '')
    lodo.append({**base, 'name': f'lodo_pem_{tag}', 'exclude_datasets': [d], 'test': True, 'out': 'lodo'})
    lodo.append({**base, 'name': f'lodo_none_{tag}', 'mem': 'none', 'exclude_datasets': [d], 'test': True, 'out': 'lodo'})
json.dump(lodo, open(OUT / 'lodo.json', 'w'), indent=1)
abl = [{**base, 'name': 'abl_popmem', 'mem': 'population', 'test': True, 'out': 'ablation'},
       {**base, 'name': 'abl_notod', 'key': {**base.get('key', {'keylen': 24, 'w_shape': 1, 'w_level': 1, 'w_slope': 1}), 'w_tod': 0.0}, 'test': True, 'out': 'ablation'},
       {**base, 'name': 'abl_k8', 'K': 8, 'test': True, 'out': 'ablation'}]
json.dump(abl, open(OUT / 'ablation.json', 'w'), indent=1)
print(len(final), len(lodo), len(abl))

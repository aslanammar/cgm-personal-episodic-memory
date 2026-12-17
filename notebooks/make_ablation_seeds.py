"""Revision R1 (reviewer major comment 3): repeat every component ablation with seeds 123 and 2026, identical
configuration otherwise (outputs/configs/ablation.json holds the seed-42 runs)."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
abl = json.load(open(ROOT / 'outputs' / 'configs' / 'ablation.json'))
out = []
for seed in (123, 2026):
    for c in abl:
        out.append({**c, 'seed': seed, 'name': f"{c['name']}_s{seed}"})
json.dump(out, open(ROOT / 'outputs' / 'configs' / 'ablation_seeds.json', 'w'), indent=1)
print(len(out), 'configs ->', [c['name'] for c in out])

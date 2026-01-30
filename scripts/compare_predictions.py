"""小规模对比预测：同一溶质在不同溶剂/温度下的 logS 预测。

用法（默认就能跑）：
  python scripts/compare_predictions.py

可选参数：
  --model models/best_model_bigsoldb2_molefrac.pt
  --out results/compare_predictions.csv

说明：
- 主要用于快速验证“条件化（solvent/temp）”是否在推理时产生可见差异。
- 默认避免使用 solute=water（predict.py 对水有物理规则覆盖，会影响验证）。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

import pandas as pd

# allow running from scripts/ folder
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from predict import SolubilityPredictor


DEFAULT_SOLUTES = [
    # nonpolar / aromatic
    ("benzene", "c1ccccc1"),
    # polar protic
    ("phenol", "Oc1ccccc1"),
    # carboxylic acid
    ("benzoic_acid", "O=C(O)c1ccccc1"),
    # amide (DMF as solute)
    ("dmf", "CN(C)C=O"),
    # moderately polar
    ("acetone", "CC(=O)C"),
]

DEFAULT_SOLVENTS = [
    "water",
    "methanol",
    "ethanol",
    "acetone",
    "acetonitrile",
    "dmso",
    "ethyl acetate",
    "chloroform",
    "dichloromethane",
    "toluene",
    "hexane",
]

DEFAULT_TEMPS_C = [25.0, 50.0]


def _parse_list_arg(values: List[str]) -> List[str]:
    out: List[str] = []
    for v in values:
        if v is None:
            continue
        v = str(v).strip()
        if not v:
            continue
        # allow comma-separated
        parts = [p.strip() for p in v.split(',') if p.strip()]
        out.extend(parts)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='models/best_model_bigsoldb2_molefrac.pt')
    ap.add_argument('--out', default='results/compare_predictions.csv')
    ap.add_argument('--solvents', nargs='*', default=None, help='override solvents list (comma-separated supported)')
    ap.add_argument('--temps', nargs='*', default=None, help='override temps in Celsius (comma-separated supported)')
    args = ap.parse_args()

    model_path = args.model
    out_path = args.out

    predictor = SolubilityPredictor(model_path)

    solvents = DEFAULT_SOLVENTS
    if args.solvents:
        solvents = _parse_list_arg(args.solvents)

    temps = DEFAULT_TEMPS_C
    if args.temps:
        temps = [float(x) for x in _parse_list_arg(args.temps)]

    rows = []
    for solute_name, solute_smiles in DEFAULT_SOLUTES:
        for temp_c in temps:
            for solvent in solvents:
                try:
                    pred = predictor.predict(solute_smiles, solvent=solvent, temp=float(temp_c))
                except Exception as e:
                    pred = None
                    err = str(e)
                else:
                    err = None

                rows.append({
                    'solute': solute_name,
                    'solute_smiles': solute_smiles,
                    'solvent': solvent,
                    'temp_c': float(temp_c),
                    'pred_logS': pred,
                    'error': err,
                })

    df = pd.DataFrame(rows)

    # 快速统计：每个溶质在 25C 下跨溶剂的波动（std / range）
    summary_rows = []
    for solute_name, _ in DEFAULT_SOLUTES:
        sub = df[(df['solute'] == solute_name) & (df['temp_c'] == temps[0]) & (df['pred_logS'].notna())]
        if len(sub) == 0:
            continue
        summary_rows.append({
            'solute': solute_name,
            'temp_c': float(temps[0]),
            'n': int(len(sub)),
            'pred_std': float(sub['pred_logS'].std()),
            'pred_min': float(sub['pred_logS'].min()),
            'pred_max': float(sub['pred_logS'].max()),
            'pred_range': float(sub['pred_logS'].max() - sub['pred_logS'].min()),
        })

    summary = pd.DataFrame(summary_rows).sort_values(['pred_range'], ascending=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)

    print('[OK] Wrote:', out_path)
    print('\n[Quick check] solvent-conditional variation at temp_c=', temps[0])
    if not summary.empty:
        print(summary.to_string(index=False))
    else:
        print('No valid predictions to summarize.')

    # 展示一个简短的透视表（25C）
    show_temp = float(temps[0])
    pv = df[df['temp_c'] == show_temp].pivot_table(index='solute', columns='solvent', values='pred_logS', aggfunc='mean')
    print('\n[Preview] pivot table (temp_c=%.1f) showing first 6 solvents:' % show_temp)
    cols = list(pv.columns)[:6]
    print(pv[cols].round(3).to_string())


if __name__ == '__main__':
    main()

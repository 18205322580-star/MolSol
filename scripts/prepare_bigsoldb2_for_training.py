"""把 BigSolDB v2.0 转成项目可直接训练的 CSV。

输入（下载后）：
  data/external/BigSolDBv2.0.csv

输出：
    - data/bigsoldb2_molL_for_training.csv        (logS = LogS(mol/L)，溶剂覆盖较少)
    - data/bigsoldb2_molefrac_for_training.csv    (logS = log10(Solubility(mole_fraction))，溶剂覆盖更全)

输出列：
  - smiles   (溶质 SMILES)
  - solvent  (溶剂名称)
    - solvent_smiles (溶剂 SMILES，来自 BigSolDBv2.0)
  - temp     (摄氏温度)
  - logS     (log10 mol/L，如果源数据提供的是 LogS(mol/L))
  - dielectric (可选：若在 data/solvent_properties.csv 查到则填充，否则为空)

注意：BigSolDB v2.0 含大量溶剂；本项目目前仅有少量溶剂介电常数表，
未知溶剂的 dielectric 会保持为空（训练时会被置为 0）。
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd


def main() -> None:
    in_path = os.path.join("data", "external", "BigSolDBv2.0.csv")
    out_path_molL = os.path.join("data", "bigsoldb2_molL_for_training.csv")
    out_path_molefrac = os.path.join("data", "bigsoldb2_molefrac_for_training.csv")

    if not os.path.exists(in_path):
        raise SystemExit(f"Input not found: {in_path}. Run scripts/download_multisolvent_datasets.py first")

    df = pd.read_csv(in_path)

    # 必备列
    required = ["SMILES_Solute", "Temperature_K", "Solvent", "SMILES_Solvent"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in BigSolDBv2.0: {missing}")

    base = pd.DataFrame({
        "smiles": df["SMILES_Solute"].astype(str),
        "solvent": df["Solvent"].astype(str),
        "solvent_smiles": df["SMILES_Solvent"].astype(str),
        "temp": pd.to_numeric(df["Temperature_K"], errors="coerce") - 273.15,
    })

    # 输出1：mol/L 版本（如果 LogS(mol/L) 存在）
    target_col = None
    for c in ["LogS(mol/L)", "LogS(mol/L) "]:
        if c in df.columns:
            target_col = c
            break
    if target_col is None:
        candidates = [c for c in df.columns if "logs" in c.lower() and "mol" in c.lower()]
        if candidates:
            target_col = candidates[0]

    out_molL = None
    if target_col is not None:
        out_molL = base.copy()
        out_molL["logS"] = pd.to_numeric(df[target_col], errors="coerce")
        out_molL = out_molL.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["smiles", "solvent", "temp", "logS"]).reset_index(drop=True)

        # 数据清洗：对“完全互溶/超上限”的条目做上限截断。
        # 这里使用一个统一上限 logS=2（mol/L 尺度），符合项目演示需求。
        # 注：更严格的做法是依据具体溶剂密度/摩尔体积推导上限。
        out_molL["logS"] = out_molL["logS"].clip(upper=2.0)

    # 输出2：mole fraction 版本（覆盖更全）
    if "Solubility(mole_fraction)" not in df.columns:
        raise SystemExit("Missing column: Solubility(mole_fraction)")
    mf = pd.to_numeric(df["Solubility(mole_fraction)"], errors="coerce").astype(float)
    # 防止 log(0)；同时 mole fraction 物理上不应超过 1
    mf = np.clip(mf, 1e-30, 1.0)
    out_molefrac = base.copy()
    out_molefrac["logS"] = np.log10(mf)
    out_molefrac = out_molefrac.replace([float("inf"), float("-inf")], pd.NA).dropna(subset=["smiles", "solvent", "temp", "logS"]).reset_index(drop=True)

    # 可选：补 dielectric（能匹配到的才填）
    def attach_dielectric(out: pd.DataFrame) -> pd.DataFrame:
        spath = os.path.join("data", "solvent_properties.csv")
        if not os.path.exists(spath):
            return out
        sp = pd.read_csv(spath)
        if "solvent" not in sp.columns or "dielectric" not in sp.columns:
            return out
        sp = sp[["solvent", "dielectric"]].copy()
        sp["solvent_lc"] = sp["solvent"].astype(str).str.lower()
        out["solvent_lc"] = out["solvent"].astype(str).str.lower()
        out = out.merge(sp[["solvent_lc", "dielectric"]], on="solvent_lc", how="left")
        out = out.drop(columns=["solvent_lc"])
        return out

    os.makedirs("data", exist_ok=True)
    out_molefrac = attach_dielectric(out_molefrac)
    out_molefrac.to_csv(out_path_molefrac, index=False)
    print(f"[OK] Wrote: {out_path_molefrac}  rows={len(out_molefrac)}")

    if out_molL is not None:
        out_molL = attach_dielectric(out_molL)
        out_molL.to_csv(out_path_molL, index=False)
        print(f"[OK] Wrote: {out_path_molL}  rows={len(out_molL)}")
    else:
        print("[WARN] No LogS(mol/L) column found; skipped mol/L output")


if __name__ == "__main__":
    main()

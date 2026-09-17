#!/usr/bin/env python3
"""Build the V6 solvent physical-chemistry table from audited source rows.

Only the 55 solvents already selected by ``reports/solvent_coverage.csv`` are
written.  Missing source values remain missing; this script never estimates,
copies from a neighbouring solvent, or derives a property from a model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.physchem import PHYSICAL_PROPERTIES, load_physchem_table, physical_coverage, validate_provenance_table


MN_SDD = "https://comp.chem.umn.edu/solvation/mnsddb.pdf"
WILEY_SOLVENTS = "https://catalogimages.wiley.com/images/db/pdf/0471498491.excerpt.pdf"
HAMBURG_SOLVENTS = "https://www-archiv.fdm.uni-hamburg.de/b-online/library/newton/Chy251_253/Lectures/Solvents/Solvents.html"
HANSEN_TABLE = "https://chemistry-europe.onlinelibrary.wiley.com/doi/10.1002/cctc.202301393"


# Minnesota Solvent Descriptor Database: n25 at 298 K and dielectric constant
# at 298 K.  Names below are the display names used by the current 55-solvent
# coverage file; no value is inferred when the MN table has no exact entry.
MN_N25_EPSILON: dict[str, tuple[float, float]] = {
    "ethanol": (1.3593, 24.852),
    "methanol": (1.3265, 32.613),
    "isopropanol": (1.3752, 19.264),
    "ethyl acetate": (1.3704, 5.9867),
    "n-propanol": (1.3837, 20.524),
    "water": (1.3323, 78.355),
    "acetone": (1.3559, 20.493),
    "n-butanol": (1.3971, 17.332),
    "acetonitrile": (1.3416, 35.688),
    "DMF": (1.4280, 37.219),
    "isobutanol": (1.3938, 16.777),
    "toluene": (1.4936, 2.3741),
    "methyl acetate": (1.3589, 6.8615),
    "1,4-dioxane": (1.4204, 2.2099),
    "2-butanone": (1.3764, 18.246),
    "THF": (1.4044, 7.4257),
    "n-pentanol": (1.4080, 15.13),
    "sec-butanol": (1.3949, 15.944),
    "n-butyl acetate": (1.3923, 4.9941),
    "n-propyl acetate": (1.3822, 5.5205),
    "n-hexane": (1.3722, 1.8819),
    "cyclohexane": (1.4235, 2.0165),
    "DMSO": (1.4783, 46.826),
    "ethylene glycol": (1.4306, 40.245),
    "chloroform": (1.4431, 4.7113),
    "n-octanol": (1.4279, 9.8629),
    "acetic acid": (1.3698, 6.2528),
    "dichloromethane": (1.4212, 8.93),
    "cyclohexanone": (1.4507, 15.619),
    "ethyl formate": (1.3575, 8.3310),
    "DMAc": (1.4358, 37.781),
    "1,2-dichloroethane": (1.4425, 10.125),
    "n-heptane": (1.3855, 1.9113),
    "benzene": (1.4972, 2.2706),
    "n-hexanol": (1.4162, 12.51),
    "2-methoxyethanol": (1.4003, 17.2),
    "tetrachloromethane": (1.4574, 2.2280),
    "2-pentanone": (1.3885, 15.200),
    "MIBK": (1.3940, 12.887),
    "n-heptanol": (1.4224, 11.321),
    "tert-butanol": (1.3852, 12.47),
    "diethyl ether": (1.3496, 4.2400),
    "chlorobenzene": (1.5221, 5.6968),
}


# Room-temperature dipole moments in Debye from a university solvent table.
# The table is used only for the exact named entries below.
DIPOLE_MOMENT_D: dict[str, float] = {
    "water": 1.85,
    "methanol": 1.70,
    "ethanol": 1.69,
    "n-propanol": 1.68,
    "n-butanol": 1.66,
    "acetic acid": 1.74,
    "acetone": 2.88,
    "2-butanone": 2.78,
    "ethyl acetate": 1.78,
    "acetonitrile": 3.92,
    "DMF": 3.82,
    "DMSO": 3.96,
    "benzene": 0.00,
    "diethyl ether": 1.15,
    "THF": 1.63,
    "dichloromethane": 1.60,
    "tetrachloromethane": 0.00,
}


# Kamlet-Taft alpha/beta/pi* values transcribed from the selected-solvent
# handbook table.  These are solvatochromic descriptors, not Abraham a/b.
KT: dict[str, tuple[float, float, float]] = {
    "water": (1.17, 0.47, 1.09),
    "methanol": (0.98, 0.66, 0.60),
    "ethanol": (0.86, 0.75, 0.54),
    "DMSO": (0.00, 0.76, 1.00),
    "DMF": (0.00, 0.69, 0.88),
    "acetonitrile": (0.19, 0.40, 0.75),
    "acetone": (0.08, 0.43, 0.71),
    "ethyl acetate": (0.00, 0.45, 0.55),
    "THF": (0.00, 0.55, 0.58),
    "diethyl ether": (0.00, 0.47, 0.27),
    "dichloromethane": (0.13, 0.10, 0.82),
    "chloroform": (0.20, 0.10, 0.58),
    "tetrachloromethane": (0.00, 0.10, 0.28),
    "benzene": (0.00, 0.10, 0.59),
    "toluene": (0.00, 0.11, 0.54),
    "n-hexane": (0.00, 0.00, -0.04),
    "cyclohexane": (0.00, 0.00, 0.00),
}


# Hansen values from the peer-reviewed table in Amin et al., ChemCatChem
# (2024). Units are MPa**0.5.  Values are kept sparse by design.
HANSEN: dict[str, tuple[float, float, float]] = {
    "DMSO": (18.4, 16.4, 10.2),
    "acetonitrile": (15.3, 18.0, 6.1),
    "DMF": (17.4, 13.7, 11.3),
    "NMP": (18.0, 12.3, 7.2),
    "methanol": (14.7, 12.3, 22.3),
    "ethanol": (15.8, 8.8, 19.4),
    "isopropanol": (15.8, 6.1, 16.4),
    "acetone": (15.5, 10.4, 7.0),
    "2-butanone": (16.0, 9.0, 5.1),
    "THF": (16.8, 5.7, 8.0),
    "ethyl acetate": (15.8, 5.3, 7.2),
    "1,4-dioxane": (17.5, 1.8, 9.0),
    "toluene": (18.0, 1.4, 2.0),
    "benzene": (18.4, 0.0, 2.0),
    "n-hexane": (14.9, 0.0, 0.0),
}


# PubChem PUG-View entries selected when the density field carried an explicit
# 20--25 C value and a peer-reviewed CRC/handbook reference.  The URL is kept
# per solvent in the companion table so the row can be re-audited.
DENSITY_G_ML: dict[str, tuple[float, float, str]] = {
    "ethanol": (0.7893, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/702/JSON?heading=Density"),
    "ethyl acetate": (0.9003, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8857/JSON?heading=Density"),
    "acetone": (0.7845, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/180/JSON?heading=Density"),
    "isobutanol": (0.8018, 24.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/6560/JSON?heading=Density"),
    "methyl acetate": (0.9342, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/6584/JSON?heading=Density"),
    "1,4-dioxane": (1.0337, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/31275/JSON?heading=Density"),
    "THF": (0.8833, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8028/JSON?heading=Density"),
    "n-butyl acetate": (0.8825, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/31272/JSON?heading=Density"),
    "n-propyl acetate": (0.8820, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7997/JSON?heading=Density"),
    "n-hexane": (0.6606, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8058/JSON?heading=Density"),
    "ethylene glycol": (1.1135, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/174/JSON?heading=Density"),
    "chloroform": (1.4788, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/6212/JSON?heading=Density"),
    "n-octanol": (0.8262, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/957/JSON?heading=Density"),
    "propylene glycol": (1.0361, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/1030/JSON?heading=Density"),
    "2-ethoxyethanol": (0.9253, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8076/JSON?heading=Density"),
    "n-heptane": (0.6795, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8900/JSON?heading=Density"),
    "benzene": (0.8756, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/241/JSON?heading=Density"),
    "2-methoxyethanol": (0.9647, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8019/JSON?heading=Density"),
    "isobutyl acetate": (0.8712, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8038/JSON?heading=Density"),
    "tetrachloromethane": (1.5940, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/5943/JSON?heading=Density"),
    "MIBK": (0.7965, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/7909/JSON?heading=Density"),
    "transcutol": (0.9885, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/8146/JSON?heading=Density"),
    "MTBE": (0.7353, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/15413/JSON?heading=Density"),
    "dimethyl carbonate": (1.0636, 25.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/12021/JSON?heading=Density"),
    "tert-butanol": (0.7886, 20.0, "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view/data/compound/6386/JSON?heading=Density"),
}


def _missing_cell() -> tuple[float, str, str, str, str]:
    return (float("nan"), "not_reported", "not_reported", "not_found_in_audited_sources", "missing_after_source_audit")


def _cell(value: float, unit: str, temperature: object, source: str, source_type: str) -> tuple[float, str, object, str, str]:
    return (float(value), unit, temperature, source, source_type)


def main() -> int:
    coverage = pd.read_csv(ROOT / "reports" / "solvent_coverage.csv", low_memory=False)
    flag = coverage["meets_default_coverage"].astype(str).str.lower().eq("true")
    solvents = coverage.loc[flag, ["solvent", "SMILES"]].copy()
    if len(solvents) != 55:
        raise RuntimeError(f"expected the current 55 production solvents, found {len(solvents)}")
    if solvents["SMILES"].duplicated().any():
        raise RuntimeError("current production solvent SMILES are not unique")

    rows: list[dict] = []
    provenance: list[dict] = []
    for _, item in solvents.iterrows():
        name = str(item["solvent"])
        row = {"canonical_solvent_smiles": str(item["SMILES"]), "display_name": name}

        def add(property_name: str, cell: tuple[float, str, object, str, str]) -> None:
            value, unit, temperature, source, source_type = cell
            row[property_name] = value
            row[f"{property_name}_unit"] = unit
            row[f"{property_name}_reference_temperature_C"] = temperature
            row[f"{property_name}_source"] = source
            row[f"{property_name}_source_type"] = source_type
            provenance.append(
                {
                    "canonical_solvent_smiles": str(item["SMILES"]),
                    "display_name": name,
                    "property_name": property_name,
                    "value": value,
                    "unit": unit,
                    "reference_temperature_C": temperature,
                    "source_reference": source,
                    "source_type": source_type,
                }
            )

        if name in MN_N25_EPSILON:
            n25, epsilon = MN_N25_EPSILON[name]
            add("dielectric_constant", _cell(epsilon, "dimensionless", 25.0, MN_SDD, "curated_database"))
            add("refractive_index_D25", _cell(n25, "dimensionless", 25.0, MN_SDD, "curated_database"))
        else:
            add("dielectric_constant", _missing_cell())
            add("refractive_index_D25", _missing_cell())

        if name in DIPOLE_MOMENT_D:
            add("dipole_moment", _cell(DIPOLE_MOMENT_D[name], "debye", "20-25", HAMBURG_SOLVENTS, "university_curated_table"))
        else:
            add("dipole_moment", _missing_cell())
        if name in DENSITY_G_ML:
            density, temperature, source = DENSITY_G_ML[name]
            add("density", _cell(density, "g/mL", temperature, source, "PubChem_CRC_peer_reviewed"))
        else:
            add("density", _missing_cell())
        if name in KT:
            alpha, beta, pi_star = KT[name]
            add("kamlet_taft_alpha", _cell(alpha, "dimensionless", "20-25", WILEY_SOLVENTS, "handbook_table"))
            add("kamlet_taft_beta", _cell(beta, "dimensionless", "20-25", WILEY_SOLVENTS, "handbook_table"))
            add("kamlet_taft_pi_star", _cell(pi_star, "dimensionless", "20-25", WILEY_SOLVENTS, "handbook_table"))
        else:
            add("kamlet_taft_alpha", _missing_cell())
            add("kamlet_taft_beta", _missing_cell())
            add("kamlet_taft_pi_star", _missing_cell())
        if name in HANSEN:
            delta_d, delta_p, delta_h = HANSEN[name]
            add("hansen_delta_D", _cell(delta_d, "MPa^0.5", "20-25", HANSEN_TABLE, "peer_reviewed_table"))
            add("hansen_delta_P", _cell(delta_p, "MPa^0.5", "20-25", HANSEN_TABLE, "peer_reviewed_table"))
            add("hansen_delta_H", _cell(delta_h, "MPa^0.5", "20-25", HANSEN_TABLE, "peer_reviewed_table"))
        else:
            add("hansen_delta_D", _missing_cell())
            add("hansen_delta_P", _missing_cell())
            add("hansen_delta_H", _missing_cell())
        rows.append(row)

    output = pd.DataFrame(rows)
    output = output[["canonical_solvent_smiles", "display_name"] + [column for property_name in PHYSICAL_PROPERTIES for column in ([property_name] + [f"{property_name}_{suffix}" for suffix in ("unit", "reference_temperature_C", "source", "source_type")])]]
    provenance_frame = pd.DataFrame(provenance)
    validate_provenance_table(provenance_frame)
    output_path = ROOT / "data" / "solvent_physchem_v1.csv"
    provenance_path = ROOT / "data" / "solvent_physchem_v1_provenance.csv"
    if output_path.exists() or provenance_path.exists():
        raise FileExistsError("refusing to overwrite an existing V1 solvent table")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(output_path, index=False, na_rep="")
    provenance_frame.to_csv(provenance_path, index=False, na_rep="")
    loaded = load_physchem_table(output_path)
    summary = {
        "table": str(output_path),
        "provenance": str(provenance_path),
        "n_solvents": len(loaded),
        "primary_key": "canonical_solvent_smiles",
        "coverage": physical_coverage(loaded),
        "missing_values_are_nan": True,
        "no_temperature_extrapolation": True,
        "sources": {
            "dielectric_and_refractive": MN_SDD,
            "dipole": HAMBURG_SOLVENTS,
            "density": "PubChem PUG-View rows with peer-reviewed CRC/handbook references",
            "kamlet_taft": WILEY_SOLVENTS,
            "hansen": HANSEN_TABLE,
        },
    }
    (ROOT / "data" / "solvent_physchem_v1_coverage.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

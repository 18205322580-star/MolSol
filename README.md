# MolSol

MolSol is a CPU-first, evidence-grounded benchmark for predicting

`solute + solvent + temperature -> solubility`.

The primary target is `log10(Solubility(mole_fraction))`. The secondary target
is `logS_Lsolvent`, the published mol/L conversion based on litres of pure
solvent; it is deliberately not called molarity.

The project keeps the earlier direct/thermodynamic experiments as archived
evidence. The active production track is known-solvent lab screening, and its
formal results use fixed, manifest-backed group splits rather than random row
splits. Every result stores the dataset hashes, split hash, configuration,
seed, and prediction rows needed for later auditing.

## V6 release

The V6 release is the current research checkpoint. Its production route is a
CPU-first CatBoostRegressor for `novel solute + known solvent + temperature`,
with target `log10(mole fraction)`. The final formal cold-solute 5-fold
benchmark reports RMSE `0.775229`, MAE `0.593231`, R² `0.577168`, and
top-3 mean regret `0.038769`. The optional CatBoostRanker was benchmarked but
not deployed because it was worse than regression on the same candidate
groups.

Read the release evidence in [`reports/v6/final_report.md`](reports/v6/final_report.md)
and use the immutable production bundle under `models/production_model_v6/`.

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e '.[dev,catboost]'
.venv/bin/python scripts/download_bigsoldb.py
.venv/bin/python scripts/audit_dataset.py
.venv/bin/python scripts/build_processed.py
.venv/bin/python scripts/build_feature_cache.py
.venv/bin/python scripts/generate_splits.py
.venv/bin/python scripts/generate_source_holdout.py
.venv/bin/python scripts/generate_strict_manifests.py
.venv/bin/python -m pytest
```

Do not treat any metric as a scientific result until the corresponding script
has run successfully against a fixed split and saved predictions.

Completed-run utilities:

```bash
.venv/bin/python scripts/run_direct_benchmark.py --benchmark cold_solute --model catboost --feature-spec C_both_desc_temp
.venv/bin/python scripts/feature_ablation.py --benchmark cold_solute
.venv/bin/python scripts/run_thermo_oracle.py --model catboost
.venv/bin/python scripts/check_optional_baselines.py
.venv/bin/python scripts/write_final_report.py
```

The checked-in code does not claim Chemprop or FASTPROP/FASTSOLV results when
those external implementations are unavailable. See `reports/final_report.md`
after running the commands above.

## Known-solvent lab mode

The production tool handles `novel solute + known solvent + temperature`. It
predicts `log10(mole fraction)` and emits `logS_Lsolvent` only when solvent
density is supplied. With an empty lab solvent list, it uses the 55 solvents
meeting the default coverage rule (at least 50 rows and 20 unique solutes); it
does not invent a lab-specific solvent panel.

```bash
.venv/bin/python scripts/build_solvent_coverage.py
.venv/bin/python scripts/run_v5_development.py --feature-set F --model catboost --n-estimators 130 --catboost-params-json configs/v5_hpo_candidate.json
.venv/bin/python scripts/run_v5_formal.py --feature-set F --model catboost --n-estimators 130 --catboost-params-json configs/v5_hpo_candidate.json
.venv/bin/python scripts/build_production_model.py --force
.venv/bin/python models/production_model/predict.py --input-csv input.csv --output predictions.csv
.venv/bin/python models/production_model/predict_screen.py --solute-smiles 'CCOc1ccccc1' --temperature-C 25
.venv/bin/python scripts/update_lab_data.py

# V6 production bundle
.venv/bin/python scripts/predict_v6.py --model-dir models/production_model_v6 --solute-smiles 'CCOc1ccccc1' --solvent-smiles 'CCO' --temperature-C 25
.venv/bin/python scripts/predict_screen_v6.py --model-dir models/production_model_v6 --solute-smiles 'CCOc1ccccc1' --temperature-C 25 --solvents 'ethanol,water,acetonitrile'
```

The production bundle records its feature schema, train-only filter, model
parameters, categorical mappings, cache hashes, and domain warnings under
`models/production_model_v6/`. The V5 ablation, HPO, ensemble, kNN, and residual
correction decisions are summarized in `reports/final_report.md`; V6 evidence
is summarized in `reports/v6/final_report.md`.

## Data provenance

The default source is the BigSolDB 2.2 Zenodo record. Raw files are downloaded
without modification and made read-only after verification. The source record,
URLs, MD5, SHA256, download timestamp, and schema observations are saved under
`data/raw/` and `reports/`.

## Scope boundaries

Mixture solvents, foundation models, and predicted melting-point/fusion-
enthalpy models are not part of the active lab tool. The earlier
thermodynamic-oracle/Tm/Hfus/Sobolev/graph-model exploration remains archived;
it is not silently used by production.

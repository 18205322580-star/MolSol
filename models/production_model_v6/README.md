# MolSol V6 production bundle

This bundle predicts `log10(mole fraction)` for a solute/solvent/temperature row.
The regression output is `predicted_log_mole_fraction`.  The optional
`ranking_score` is produced by CatBoostRanker and is never a logS value;
when no Ranker is deployed, screening ranks explicitly fall back to the
regression prediction.

- dataset rows: 125433
- feature set: F
- physical stage: P0
- deployed Ranker: False
- selected production solvents: 55

Use `predict.py` and `predict_screen.py` in this directory or the corresponding
repository scripts with `--model-dir models/production_model_v6`.

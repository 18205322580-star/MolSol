# Project overview

## Research question

Can a direct molecular model screen a novel solute across a known laboratory
solvent panel at a specified temperature, with honest domain warnings?

## Evidence hierarchy

1. Raw dataset and source-file hashes.
2. Stable canonicalized records and explicit target identities.
3. Fixed group split manifests with zero-overlap tests.
4. Paired predictions on identical test rows.
5. Bootstrap confidence intervals at the scientifically relevant unit
   (solute, solvent, source, or screening group).

Numbers are never written into reports before the run that produced them.
Unknown, not reported, and invalid values remain distinguishable from zero.

## Benchmark tracks

- Cold solute: unseen solute identity.
- Cold scaffold: unseen Murcko scaffold.
- Cold solvent: unseen solvent identity.
- Double cold: unseen solute and unseen solvent, with cross quadrants excluded.
- New-source holdout: v2.2 sources absent from verified v2.0 source IDs when
  the join is possible; it is not called temporal validation.
- Temperature extrapolation: only within a source- and pair-consistent curve.

The fast development gate is `development_cold_solute_fold0.json`; only a
candidate that improves that gate is promoted to the full five-fold
`cold_solute.json` benchmark. The promoted V5 candidate uses full RDKit 2-D,
Mordred 2-D, solute and solvent Morgan, both MACCS fingerprints, and
temperature features with a train-only missingness/variance filter.

## Model tracks

- Simple fixed-feature baselines.
- CatBoost direct predictor with documented ablations.
- FASTPROP/FASTSOLV-style adapter only when an actual implementation and target
  definition are verified.
- Chemprop adapter when the library is installed and its version is recorded.
- Thermodynamic oracle: observed `Tm` and `DeltaHfus`, predicted `ln(gamma)`.
- Fully predicted thermodynamic track only after the oracle gate passes.
- Production known-solvent track: CatBoost on V5 feature set F, with fixed
  inner-validation HPO parameters and a separate prediction CLI.

## Current evidence checkpoint

The current saved checkpoint contains the original five-benchmark evidence,
the V5 cold-solute development and formal runs, the V6 HPO/formal comparison,
audited solvent physical-property table, Ranker negative result,
solvent-error diagnostics, and a reproducible V6 production bundle. Chemprop
and FASTPROP/FASTSOLV are recorded as optional unavailable tracks rather than
being replaced by unverified models. Thermodynamic-oracle and other abandoned
high-complexity tracks remain archived and are not used by the production tool.

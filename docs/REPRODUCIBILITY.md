# Reproducibility

Use Python 3.12. The serving dependency pins are from the project’s verified backend package. The research requirements add training dependencies, including the Optuna version from the archived V2 recipe. The existing serving environment passed pip check. A fresh external installation and a complete experimental replay remain separate verification tasks.

| Stage | Code and inputs |
|---|---|
| Common source | data/regression/burak_17_1/source/ contains the portable preparation and loader sources, feature schema and chronological split |
| V1 / fold runs | common/training/cli.py and regression/scripts/burak_17_1/ with the approved dataset and fit manifest |
| Monthly V2 / regression V3 | regression/scripts/monthly_v2/run_v2.py and regression/scripts/regression_v3/run.py |
| Fixed E0 and external inputs | regression/scripts/final_e0_ml, external_fx, external_comparison and final_regression with archived fit and source contracts |
| Directions | classification/e0_resul_v17 for integration, classification/scripts for V2 and final models |
| Clustering | clustering/scripts for features, compare, stability and finalize stages |
| Serving | app/, common/inference/, automation/ and manually provisioned artifacts |

Project recipe JSONs are retained. Local paths in selected code and readable config copies were made root-relative. Frozen provenance files and delivery archives are provisioned from the trusted runtime/training bundle, since rewritten configuration files cannot replace their originals for hash checks. Some research scripts depend on intermediate artifacts and team delivery archives. A fresh checkout does not reproduce bit-for-bit results by itself. Never point research commands to the active working project.

Use python -m common.training.cli --help for available experiment actions. Runtime health and Swagger checks are documented in [API](API.md). Project tests may require the approved archive fixtures, snapshot and stored models. Source-only validation covers compilation and Git staging. Artifact-assisted smoke checks were run in an isolated temporary copy.

Scheduler operational entry point is python -m automation.update_pipeline schedule. Use status to inspect state and the permitted offline evidence for rehearsal. Source collection and activation require a configured artifact root. 

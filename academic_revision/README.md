# Academic revision · E0 development results

See [English README](../README.md) and [Türkçe README](../README_TR.md) for project context.

| Resolution | Tasks | Algorithms | Completed CV folds |
|---|---:|---:|---:|
| Daily | 2 | 10 | 60 |
| Weekly | 2 | 10 | 60 |
| Monthly | 2 | 10 | 60 |
| Total | 6 | 10 | 180 |

[Fold metrics](../reports/academic_revision/e0_cv_folds.csv) · [Means and sample standard deviations](../reports/academic_revision/e0_cv_summary.csv)

The CSVs contain aggregate metrics, counts and provenance flags. The full and selection-eligible partitions are reported independently. The latter contains labels observable by the development decision date. Daily primary error combines matched seven-day windows with at least four observed days. Weekly and monthly primary error averages the series Macro MAE across horizons. Compare only matching tasks and scopes. These CV scores are development evidence. No revised finalist, main-validation or retrospective score is claimed.

![Weekly development CV scores](../reports/academic_revision/weekly_cv.svg)

[Daily comparison](../reports/academic_revision/daily_cv.svg) · [Monthly comparison](../reports/academic_revision/monthly_cv.svg)

## Scope and provenance

E0 uses the verified 17.1 price-history, calendar and product features. No external economic features entered these runs. See the fold CSV for reuse and device at the individual-run level. For weekly tasks, 24 archive folds passed provenance checks and 36 were newly fitted. The final weekly batch had no failed/blocked folds. The first launch halted on an archive schema alias before training and was corrected. No transformed-cache hit was recorded. The observed elapsed runtime is not an isolated benchmark of acceleration.

The public folder contains portable research source and aggregate artifacts. Raw deliveries, trained binaries, individual forecasts, local logs, experiment journals and nonportable checksum manifests require approved local provisioning. The original frozen runs cannot be replayed from a bare clone or from path-normalized source alone. See [data access](../docs/DATASET.md) and [reproduction limits](../docs/REPRODUCIBILITY.md).

## Setup and commands

Use Python 3.12. Install the base project research requirements. PyTorch with the CUDA variant matching the host was used in the revision. PyTorch and Optuna used separate local provisioning. Start with a source-only check and the CLI help:

```powershell
py -3.12 -m compileall -q academic_revision weekly_performance_review
py -3.12 -m common.training.cli --help
```

The Phase A synthetic smoke runner may use a disposable output folder and locally installed test dependencies. Never run it against the protected training directory.

```powershell
py -3.12 -B academic_revision/smoke.py .local-smoke
```

The Phase B launchers require the trusted canonical local project, its accepted manifests and historical artifacts. The weekly worker requires the verified stopped general checkpoint, archive evidence and lock files. With those assets provisioned in a separate academic workspace the entry point is `python -B weekly_performance_review/weekly_worker.py launch`. The published code is for research inspection and guarded local replay. It does not replace the prior deployment models.

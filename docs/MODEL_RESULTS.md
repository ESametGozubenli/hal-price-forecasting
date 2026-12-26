# Model results

Historical testing is retrospective. Compare candidates only on matched task, scope and evaluation phase. The CSVs preserve support, coverage and split metadata.

- [Final regression](../reports/final_regression/nihai_alti_model.csv) · [shared baselines](../reports/final_regression/nihai_baseline_ortak.csv) · [monthly V1/V2](../reports/monthly_v2/tarihsel_test.csv) · [external research](../reports/external_comparison/karsilastirma.csv) · [monthly minimum E-ALL](../reports/final_regression/e_all_karsilastirma.csv)
- [Direction cross-validation](../reports/classification_e0/cv_ozet.csv) · [threshold distributions](../reports/classification_e0/esik_dagilimlari.csv) · [historical direction and Dummy](../reports/final_classification/tarihsel_ozet.csv)

| Five-year clustering candidate | Silhouette | Davies–Bouldin | Calinski–Harabasz | Three/five-year ARI | Sizes |
|---|---:|---:|---:|---:|---|
| K-Means | .335 | 1.144 | 50.557 | .375 | 35 / 55 |
| GMM | .392 | .918 | 20.195 | −.059 | 84 / 6 |

The 90 labels are based on log-price volatility, flat and large movement rates, long-run trend and relative spread. Rolling-window ARI was .068. The remaining 141 catalogue series do not have a cluster label. The training inventory distinguishes 585 supervised external fits and 368 clustering candidates.

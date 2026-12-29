# BAIRF: Online Assessment Reproducibility Package v1.0.0

## Scope
Reproducibility materials for “A behavioural analytics framework for characterising anomalous patterns across supervised and unsupervised online assessments” (December 2026). The code reproduces the revised manuscript's paired statistics, item-level paired tests (including Holm adjustment), feature construction, PCA, continuous IF/LOF/BARI scores, simple comparator metrics, threshold/neighbourhood/weight/seed sensitivity, K-means K=2–10 with 200 paired-student feature-row bootstrap resamples, Ward comparisons, and publication-resolution figures. It does not estimate causal effects, misconduct prevalence, or classification accuracy.

## Input and privacy
Use the authors' existing **sup_unsup combined processed_data.csv**. Required columns include studentid (pseudonymous pair key), time_seconds, grade, label (0 unsupervised/first, 1 supervised/second), q1–q30 (binary correctness). The file supplied to the authors contains 544 rows, 272 unique paired students. The code verifies the basic integrity conditions; ensure source order is retained for the seeded forest.
The raw exports contain direct identifiers and are not distributed. The shareable package intentionally excludes student-level records, including pseudonymised records, because re-identification and institutional research-data access require review. Obtain the data from the corresponding author subject to ethics and institutional access conditions. The item-category mapping and individual exclusion logs were not supplied; no unsupported comparison of cognitive categories is generated.

## Reproduce
Create a virtual environment (Python 3.12), install requirements, then:
```bash
python -m pip install -r requirements.txt
python analysis.py --data "path/to/sup_unsup combined processed_data.csv" --out recreated_outputs
```
Outputs include aggregate CSV files, stable random seeds, software metadata (summary.json), and 600-dpi PNG figures. Compare regenerated CSVs with outputs/; very small numerical differences may occur across platforms. Bootstrapping may take a few minutes. No record-level rankings, misconduct predictions or identifiers are written as outputs.

## Interpretation
The reference setting uses 10% IF contamination and illustrative BARI/LOF P90 selections (ties retained); these are not estimated misconduct prevalence. Spearman correlation, coverage, Jaccard and kappa quantify descriptive concordance, not validation. BARI includes its components directly. K-means is fitted in full standardised feature space; PCA is for display only. The bootstrap ARI compares original-cohort partitions after resampling and refitting the scaler and K-means on previously engineered feature rows. It does not test external generalisation or rerank students in each bootstrap.
All students took the unsupervised assessment first; the authors confirmed a one-month interval, identical items, both assessments contributed to course grades, and no feedback or correct answers were released before the second test. Those details are study-procedure information, not inferable from CSV.

## Expanded diagnostics in this revision
- `agreement.csv` includes Euclidean z-distance, maximum absolute z and covariance-pseudoinverse Mahalanobis distance. `baseline_union.csv` reports the union and intersection of those three P90 sets relative to BARI.
- `feature_definition_sensitivity.csv` refits IF and LOF after omitting each detector input, removing RIS from both the detectors and the composite, or replacing RPG by the signed grade difference U−S (marks). Equal weights are retained for the remaining composite terms.
- `clusterwise_bootstrap.csv` records the maximum Jaccard overlap per reference cluster and resample for K=5 and 6, for the full original cohort and out-of-bag rows. Matching can be many-to-one. `clusterwise_stability_summary.csv` includes median and percentile ranges, sub-0.50 full-cohort overlap fractions, eligible out-of-bag replicates, group size and silhouette diagnostics. Features were constructed before resampling, so out-of-bag diagnostics are not independent external validation.
- Figures 1–7 include the BAIRF workflow in Figure 1. All analytical results are generated from the verified 272 complete pairs. Of 300 originally reported students, 272 have verified complete pairs; the authors confirmed that 28 missed one session due to network connectivity problems at off-campus locations. Individual missing-session/network logs were not available for independent verification. Two entirely blank raw-export rows are not a verified student-level attrition count. Connectivity-related attrition may introduce complete-case selection bias.

## Citation

Yakubu, O., Kanzoni, I. D., Hussein, M., & Effah, E. A. (2026). *BAIRF: Online Assessment Reproducibility Package* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25762050

Repository: https://github.com/osmanyakubu-maker/bairf-online-assessment-reproducibility

Zenodo DOI: [10.5281/zenodo.25762050](https://doi.org/10.5281/zenodo.25762050)

The associated manuscript is under review; this release does not imply journal acceptance. See `CITATION.cff` for machine-readable citation metadata.

## Licences

The analysis code is licensed under the MIT License (see `LICENSE`). Documentation, non-identifying supporting outputs and figures are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0; see `LICENSE-OUTPUTS.md`). These licences do not grant access to or rights over restricted student-level records, which are not distributed. The authors' institution manages access to those data.

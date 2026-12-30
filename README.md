# Explanation reliability in unsupervised anomaly and intrusion detectors

Code and per-run results for the manuscript "Auditing Feature Attribution Reliability in Unsupervised Anomaly Detection: Validity, Faithfulness and Detection Relevance".

The study audits KernelSHAP and Integrated Gradients (IG) on three unsupervised detectors (autoencoder, denoising autoencoder, Deep SVDD) at three levels: numerical validity and consistency, faithfulness (permutation and retraining), and relevance to detection (feature injection with a clean-row placebo, and a label-based reference ranking).

## Design

- Detectors: AE, DAE, Deep SVDD (`ae`, `dae`, `svdd`)
- Seeds: 42, 123, 456, 789, 999
- Targets: UNSW-NB15 (`unsw`), SMD Group 2 (`smd`), IEC-104 (`iec104`)
- Training conditions: `single` (Single-A, one other environment), `lodo3` (Diverse, several other environments), `indomain` (benign data of the target; UNSW-NB15 and SMD only)
- 120 models in total: 45 UNSW-NB15, 45 SMD, 30 IEC-104
- File names follow the pattern `dataset_condition_detector_seedN`, for example `unsw_lodo3_dae_seed123`

## Folders

| Folder | Contents |
| --- | --- |
| `code/` | All scripts, in the run order below |
| `attr/` | KernelSHAP and IG attributions, one `.npz` file per model |
| `results/faith/` | Per-model permutation faithfulness (`rq3_*`) and agreement with reference rankings (`agree_*`) |
| `results/inject/`, `results/inject2/` | Per-model injection results. `inject2` adds the clean-row placebo and is the version reported in the manuscript |
| `results/tables/` | Summary tables that the manuscript's tables and numbers are built from |
| `retrain/` | Retraining-based faithfulness results |

## Data

The raw datasets are not included. Download them from their original sources and place them in a `data/` folder next to `code/`. The `prepare_*.py` scripts read the raw files and describe the expected paths in their headers.

- UNSW-NB15: Moustafa and Slay, 2015 (UNSW Canberra Cyber)
- SMD (Server Machine Dataset): Su et al., 2019, KDD (the OmniAnomaly repository)
- IEC 60870-5-104 Intrusion Detection Dataset: Radoglou-Grammatikis et al., IEEE Transactions on Industrial Informatics, 2022. DOI 10.21227/fj7s-f281

## Running

The scripts run in this order. `code/run_all.ps1` runs the pipeline on Windows PowerShell.

1. `prepare_iec104.py`, `prepare_smd.py`: prepare the evaluation targets
2. `train_models.py`: train the detectors
3. `verify_loading.py`, `verify_loading_new.py`: check that every checkpoint loads and reproduces its AUROC before any explanation is computed
4. `explain_attr.py`: step 1, KernelSHAP and IG attributions for every model
5. `explain_inject2.py`: step 2, injection test with a clean-row placebo (`explain_inject.py` is the earlier version without it)
6. `explain_faith.py`: step 3, permutation faithfulness and agreement with reference rankings
7. `retrain_faith.py`: retraining faithfulness (comprehensiveness and sufficiency)
8. `analyze.py`, `analyze_retrain.py`, `summarize_inject2.py`: step 4, summary tables written to `results/tables/`
9. `make_assets.py`, `make_scatter.py`: tables, figures and in-text numbers of the manuscript

Some scripts contain absolute Windows paths, for example `C:\MLProject\explainability`. Change these to your own location before running.

## Tables and their sources

| Manuscript content | File in `results/tables/` |
| --- | --- |
| Consistency between SHAP and IG | `rq1_summary.csv` |
| Stability of repeat runs | `rq2_summary.csv` |
| Permutation faithfulness | `rq3_summary.csv` |
| Agreement with the label-based reference | `rq4_agreement_summary.csv` |
| Injection with placebo, by condition | `inject2_summary.csv` |
| Injection by detector family | `inject2_by_family.csv` |
| Injection by shift size | `inject2_by_delta.csv` |
| Injection excess against AUROC | `inject2_vs_auroc.csv` |
| Retraining faithfulness | `retrain_summary.csv` |
| Detection performance | `detector_quality.csv`, `detector_auroc_by_family.csv` |

Per-model versions are in the matching `*_per_model.csv` files.

## Statistics

Intervals are hierarchical bootstrap percentile intervals (4,000 draws) over seeds and models, and describe seed variation only. No significance tests are performed.

## Citation

If you use this code, please cite the manuscript. A full reference will be added here after publication.

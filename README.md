# KR-rPPG benchmark code

Code for the KR-rPPG data descriptor. KR-rPPG is a remote photoplethysmography (rPPG) dataset of 296 adults recruited at three hospitals in Korea, with 1,166 sessions (talking, stationary rest, yaw and pitch head rotation). It provides de-identified facial video (8×8 block-averaged; 640×480, 30 fps) with synchronized CMS50E blood volume pulse (BVP), pulse rate and SpO₂. The dataset is distributed separately (Zenodo, DOI 10.5281/zenodo.23597165).

The benchmark adapts [rPPG-Toolbox](https://github.com/ubicomplab/rPPG-Toolbox) (`third_party/rPPG-Toolbox`).

## Code

| Step | Purpose | Files |
|---|---|---|
| 1 | PhysFormer loss file, which is not redistributed | `tools/fetch_physformer_loss.py` |
| 2 | KR-rPPG reference heart rate and session eligibility, from the released BVP (written to `$KR_RPPG_WORK/protocol/`) | `analysis/release_statistics/build_reference_hr.py` |
| 3 | Public datasets: session inventory, decoded frame counts for UBFC-Phys, reference heart rate from their contact BVP | `benchmark/prepare_external_inventory.py`, `benchmark/apply_decoded_frame_counts.py`, `benchmark/prepare_external_reference.py` |
| 4 | Face-crop caches | `benchmark/build_compact_cache.py` (uses the step 2 eligibility file), `benchmark/pack_compact_cache.py`, `benchmark/build_external_compact_cache.py` |
| 5 | **Training**: train/validation splits, configurations for every model, fold and dataset, training and test runs | `benchmark/make_kr_split.py` (writes `$KR_RPPG_WORK/protocol/train_valid_split.csv`), `benchmark/preprocess.py` and `benchmark/make_mmpd_split.py` (MMPD), `benchmark/make_configs.py` (writes `benchmark/configs/`), `benchmark/run.py`, `benchmark/collect_selected_checkpoints.py` (records of the selected checkpoints); models, trainers and the KR-rPPG loader in `third_party/rPPG-Toolbox/` |
| 6 | **Evaluation**: per-session heart rate from model outputs | `benchmark/collect_release_predictions.py` |
| 7 | **Evaluation**: Table 8 and Figure 3 | `benchmark/summarize_release_benchmark.py` (writes `table8.csv`, `benchmark_metrics.json` and the Figure 3 values), `analysis/release_figures/render_figure3.py` |
| 8 | Dataset statistics: Tables 1, 2, 6 and 7 and the technical-validation values (participant table, synchronized signals, frame drops estimated from timestamp gaps); each value is compared with the printed one in `manuscript_r102_check.csv` | `analysis/release_statistics/summarize_release.py` (reads the step 2 outputs), with the Table 7 estimator in `analysis/table7/table7_hr_distributions.py` |
| – | Table 10 controls trained and tested on the original videos (needs the original recordings, which are not released) | `benchmark/build_control_compact_cache.py`, `benchmark/summarize_paired_utility.py` |
| – | Checkpoint checks: published rPPG-Toolbox weights; the evaluated external weights (the MMPD- and UBFC-Phys-trained ones are not public) | `checkpoints/verify_checkpoints.py`, `benchmark/prepare_external_checkpoints.py` |
| – | De-identification transform (BFDT; library module) | `privacy/bfdt_transform.py` |

Training and test runs read the step 4 caches through `KR_RPPG_COMPACT_ROOT` (the KR-rPPG cache folder) and `RPPG_EXTERNAL_COMPACT_ROOT` (the parent of the `pure/`, `ubfc_rppg/`, `mmpd/` and `ubfc_phys/` caches); set `KR_RPPG_PACKED_CACHE=1` to read the packed form. The configurations also expand `KR_RPPG_WORK`, `KR_RPPG_ROOT`, `KR_RPPG_CHECKPOINTS`, `PURE_ROOT`, `UBFC_RPPG_ROOT`, `MMPD_ROOT`, `UBFC_PHYS_ROOT` and `RPPG_TOOLBOX_WEIGHTS`. Scripts print their arguments with `--help`. Environment: `environment/` (Python 3.10, `environment.yml`). Evaluation protocol: `protocol/analysis_protocol.json`.

## Reproduced values

Errors are in bpm. Each session has one reference heart rate that is used for every method. For KR-rPPG it is computed from the released contact BVP after skipping the first 180 frames; for the public datasets it is computed from each dataset's own contact BVP with no skip. The interval is then shortened to `common_eval_frames`, the shortest whole-chunk length over the models' chunk lengths (128, 160 and 180 frames), so that every model's prediction covers it; each prediction is cut to this length. The predicted and reference heart rates are each estimated once over that interval with the same periodogram estimator (0.6–3.3 Hz).

KR-rPPG models use the five participant-independent test folds in the dataset's `KR-rPPG/metadata/fold_assignment.csv` and a fixed 90/10 train/validation split of the remaining participants (`protocol/train_valid_split.csv`). They are trained for 10 epochs with seed 100, and the checkpoint with the lowest validation loss is kept (the earliest epoch on ties). PURE → KR-rPPG and UBFC-rPPG → KR-rPPG use the published rPPG-Toolbox weights listed in `checkpoints/checkpoints_manifest.csv`. MMPD → KR-rPPG uses models trained here on MMPD subjects 1–26, with subjects 27–33 for validation; to reproduce it, run the `benchmark/configs/mmpd_to_kr/train` configurations, which test on KR-rPPG with the epoch of lowest validation loss. UBFC-Phys → KR-rPPG uses one fixed checkpoint per model from an earlier training run with a trainer that is not part of this repository. That run used UBFC-Phys task T1, restricted to the sessions whose contact BVP agreed with a POS signal from the video (peak correlation ≥ 0.15 and heart rates within 3 bpm): 27 training sessions from subjects 1–44 and 6 validation sessions from subjects 45–56. The BVP labels of training and validation were shifted by one constant lag per recording, estimated against that signal. Training used seed 100 for 30 epochs (PhysFormer 10), and the checkpoint is the epoch with the lowest validation loss (PhysFormer: validation heart-rate RMSE). `benchmark/configs/ubfc_phys_to_kr` tests these checkpoints with the model settings they were trained with. Weights trained in this work are not included, and retraining can give slightly different values because GPU training is not bit-wise deterministic. The values below come from the evaluation code applied to the predictions of the evaluated checkpoints (`checkpoints/evaluated_checkpoints.csv`). Aggregate outputs are in `analysis/release_results/`.

**Mean absolute error (Table 8 of the data descriptor)**

| Training → test | PhysNet | PhysFormer | DeepPhys | TS-CAN | EfficientPhys |
|---|---:|---:|---:|---:|---:|
| KR-rPPG → KR-rPPG | 1.46 | 1.94 | 11.97 | 7.51 | 5.30 |
| KR-rPPG → PURE | 6.86 | 10.83 | 5.91 | 0.50 | 2.45 |
| KR-rPPG → UBFC-rPPG | 5.75 | 2.46 | 1.66 | 1.71 | 3.49 |
| KR-rPPG → MMPD | 9.41 | 8.68 | 22.21 | 16.17 | 15.47 |
| KR-rPPG → UBFC-Phys | 5.21 | 5.94 | 9.76 | 6.70 | 6.59 |
| PURE → KR-rPPG | 12.81 | 10.42 | 16.25 | 11.95 | 11.79 |
| UBFC-rPPG → KR-rPPG | 5.62 | 6.96 | 15.77 | 10.53 | 11.85 |
| MMPD → KR-rPPG | 15.01 | 10.11 | 24.89 | 13.82 | 12.71 |
| UBFC-Phys → KR-rPPG | 13.34 | 12.47 | 23.17 | 15.60 | 16.70 |

KR-rPPG → KR-rPPG: mean error over the 1,166 out-of-fold sessions (session-level MAE, as printed in Table 8). The mean of per-participant mean errors, used in the text, Table 10 and Figure 3, is 1.52, 1.99, 12.03, 7.50 and 5.33 (`mae` in `benchmark_metrics.json`; `table8_mae` holds the values above). KR-rPPG → external: mean over each fold model's test sessions, then over the five folds. External → KR-rPPG: mean over all 1,166 sessions.

**MAE by task within KR-rPPG (Figure 3 of the data descriptor; mean of per-participant mean errors)**

| Model | T00 talking | T01 stationary rest | T02 yaw rotation | T03 pitch rotation |
|---|---:|---:|---:|---:|
| PhysNet | 0.56 | 0.60 | 2.22 | 2.46 |
| PhysFormer | 0.78 | 0.86 | 2.72 | 3.39 |
| DeepPhys | 6.45 | 1.72 | 19.17 | 20.60 |
| TS-CAN | 1.58 | 0.65 | 12.03 | 15.78 |
| EfficientPhys | 1.22 | 0.82 | 9.20 | 10.01 |

**Median absolute error of 0 bpm.** Predicted and reference heart rates are maxima of periodograms over the same frames, with the FFT length set to the next power of two. Both therefore lie on a grid of 60·fs/nfft bpm, for example 0.44 bpm for a 3,328-frame stationary window and 1.76 bpm for a 640-frame rotation window. Every absolute error is a multiple of this spacing, and an error of 0 means both fell in the same bin.

**Dataset statistics.** `summarize_release.py` recomputes, from the released files, the participant counts of Tables 1, 2 and 6 (age groups from the released age intervals), Table 7 and the technical-validation values: frame drops (mean session rate 0.19%; 59.9% of sessions without drops), inter-frame intervals, BVP, device pulse rate and SpO₂ checks, reference heart rate by task, and the age-group comparisons. Each value is written next to the printed R1.02 value in `analysis/release_results/manuscript_r102_check.csv`; 107 of the 108 printed values are reproduced at the printed precision. The exception is the share of T01 device pulse-rate samples within 40–200 bpm, 99.50% (1,061,821 of 1,067,104), printed as 99.51%.

**Not regenerated from the released files.** Table 2 comorbidity counts and BMI mean ± SD (study records; the released participant table has no comorbidity data and gives BMI only as intervals), Table 4 quality-control counts, Table 9 and the Table 10 values that use the original videos (the models trained on them, and the de-identified models' errors on them; original recordings), and Figure 1 (demonstration video).

## Licence

Code in this repository: MIT (`LICENSE`). `third_party/rPPG-Toolbox` keeps its own licence (`LICENSES.md`, `THIRD_PARTY_NOTICES.md`). The dataset is distributed under its own licence.

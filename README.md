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
| 7 | **Evaluation**: summary tables | `benchmark/summarize_release_benchmark.py` (MAE, Figure 3), `benchmark/summarize_extended_metrics.py` (RMSE, MAPE, Pearson r, FFT grid) |
| 8 | Training-free baselines (POS, CHROM) | `benchmark/unsupervised_baselines.py` |
| 9 | Reference heart rate versus device pulse rate | `analysis/release_statistics/reference_device_agreement.py` |
| – | Table 7 and the dataset statistics (participant table, synchronized signals) | `analysis/release_statistics/summarize_release.py`, with the Table 7 estimator in `analysis/table7/table7_hr_distributions.py` |
| – | Table 10 controls trained and tested on the original videos (needs the original recordings, which are not released) | `benchmark/build_control_compact_cache.py`, `benchmark/summarize_paired_utility.py` |
| – | Figures 3 and 1 (Figure 1 needs the authors' demonstration video) | `analysis/release_figures/render_figure3.py`, `analysis/release_figures/render_author_figure1.py` |
| – | Checkpoint checks: published rPPG-Toolbox weights; the authors' evaluated external weights (the MMPD-trained ones are not public) | `checkpoints/verify_checkpoints.py`, `benchmark/prepare_external_checkpoints.py` |
| – | De-identification transform (library module) and release builder (`python -m krrppg_release` from `release_builder/`) | `privacy/bfdt_transform.py`, `release_builder/` |

Training and test runs read the step 4 caches through `KR_RPPG_COMPACT_ROOT` (the KR-rPPG cache folder) and `RPPG_EXTERNAL_COMPACT_ROOT` (the parent of the `pure/`, `ubfc_rppg/`, `mmpd/` and `ubfc_phys/` caches); set `KR_RPPG_PACKED_CACHE=1` to read the packed form. The configurations also expand `KR_RPPG_WORK`, `KR_RPPG_ROOT`, `KR_RPPG_CHECKPOINTS`, `PURE_ROOT`, `UBFC_RPPG_ROOT`, `MMPD_ROOT`, `UBFC_PHYS_ROOT` and `RPPG_TOOLBOX_WEIGHTS`. Scripts print their arguments with `--help`. Environment: `environment/` (benchmark: Python 3.10, `environment.yml`; release builder: Python 3.9, `requirements-release-builder.txt`). Evaluation protocol: `protocol/analysis_protocol.json`.

## Reproduced values

Errors are in bpm. Each session has one reference heart rate that is used for every method. For KR-rPPG it is computed from the released contact BVP after skipping the first 180 frames; for the public datasets it is computed from each dataset's own contact BVP with no skip. The interval is then shortened to `common_eval_frames`, the shortest whole-chunk length over the models' chunk lengths (128, 160 and 180 frames), so that every model's prediction covers it; each prediction is cut to this length. The predicted and reference heart rates are each estimated once over that interval with the same periodogram estimator (0.6–3.3 Hz).

KR-rPPG models use the five participant-independent test folds in the dataset's `KR-rPPG/metadata/fold_assignment.csv` and a fixed 90/10 train/validation split of the remaining participants (`protocol/train_valid_split.csv`). They are trained for 10 epochs with seed 100, and the checkpoint with the lowest validation loss is kept (the earliest epoch on ties). PURE → KR-rPPG and UBFC-rPPG → KR-rPPG use the published rPPG-Toolbox weights listed in `checkpoints/checkpoints_manifest.csv`. MMPD → KR-rPPG uses models trained here on MMPD subjects 1–26, with subjects 27–33 for validation; to reproduce it, run the `benchmark/configs/mmpd_to_kr/train` configurations, which test on KR-rPPG with the epoch of lowest validation loss. Weights trained in this work are not included, and retraining can give slightly different values because GPU training is not bit-wise deterministic. The values below come from the evaluation code applied to the predictions of the evaluated checkpoints (`checkpoints/evaluated_checkpoints.csv`). Aggregate outputs are in `analysis/release_results/`.

**Mean absolute error (Table 8 of the data descriptor; rows reproducible with this code)**

| Training → test | PhysNet | PhysFormer | DeepPhys | TS-CAN | EfficientPhys |
|---|---:|---:|---:|---:|---:|
| KR-rPPG → KR-rPPG | 1.52 | 1.99 | 12.03 | 7.50 | 5.33 |
| KR-rPPG → PURE | 6.86 | 10.83 | 5.91 | 0.50 | 2.45 |
| KR-rPPG → UBFC-rPPG | 5.75 | 2.46 | 1.66 | 1.71 | 3.49 |
| KR-rPPG → MMPD | 9.41 | 8.68 | 22.21 | 16.17 | 15.47 |
| KR-rPPG → UBFC-Phys | 5.21 | 5.94 | 9.76 | 6.70 | 6.59 |
| PURE → KR-rPPG | 12.81 | 10.42 | 16.25 | 11.95 | 11.79 |
| UBFC-rPPG → KR-rPPG | 5.62 | 6.96 | 15.77 | 10.53 | 11.85 |
| MMPD → KR-rPPG | 15.01 | 10.11 | 24.89 | 13.82 | 12.71 |

KR-rPPG → KR-rPPG: mean session error within each participant, then across participants. KR-rPPG → external: mean over each fold model's test sessions, then over the five folds. External → KR-rPPG: mean over all 1,166 sessions.

**Within KR-rPPG: further metrics and training-free baselines**

| Method | MAE | RMSE | MAPE (%) | Pearson r |
|---|---:|---:|---:|---:|
| PhysNet | 1.52 | 6.80 | 1.81 | 0.887 |
| PhysFormer | 1.99 | 7.54 | 2.57 | 0.854 |
| DeepPhys | 12.03 | 22.01 | 13.70 | 0.311 |
| TS-CAN | 7.50 | 16.85 | 8.65 | 0.529 |
| EfficientPhys | 5.33 | 14.48 | 5.99 | 0.613 |
| POS (training-free) | 4.54 | 11.38 | 5.37 | 0.701 |
| CHROM (training-free) | 4.25 | 10.93 | 5.03 | 0.710 |

MAE, RMSE and MAPE are weighted by participant as in Table 8; Pearson r is computed across the 1,166 sessions. POS and CHROM are the unmodified rPPG-Toolbox implementations applied to the same 72×72 face crops and scored with the same heart-rate estimator.

**MAE by task within KR-rPPG (Figure 3 of the data descriptor for the five trained models; POS and CHROM added)**

| Method | T00 talking | T01 stationary rest | T02 yaw rotation | T03 pitch rotation |
|---|---:|---:|---:|---:|
| PhysNet | 0.56 | 0.60 | 2.22 | 2.46 |
| PhysFormer | 0.78 | 0.86 | 2.72 | 3.39 |
| DeepPhys | 6.45 | 1.72 | 19.17 | 20.60 |
| TS-CAN | 1.58 | 0.65 | 12.03 | 15.78 |
| EfficientPhys | 1.22 | 0.82 | 9.20 | 10.01 |
| POS | 2.87 | 2.22 | 5.00 | 7.92 |
| CHROM | 1.82 | 1.48 | 4.44 | 9.05 |

**Training-free baselines on the external test sets (MAE)**

| Method | PURE | UBFC-rPPG | MMPD | UBFC-Phys |
|---|---:|---:|---:|---:|
| POS | 1.39 | 4.25 | 13.78 | 5.32 |
| CHROM | 4.39 | 3.56 | 14.06 | 5.60 |

Test sessions: PURE 59, UBFC-rPPG 42, MMPD 655, UBFC-Phys 101, the same as for the KR-rPPG-trained models.

**Reference heart rate versus CMS50E pulse rate (KR-rPPG).** Over the same frames, the reference minus the device pulse rate was +0.79 bpm on average (95% limits of agreement -5.60 to +7.17 bpm), with MAE 1.31 bpm and Pearson r 0.974 across 1,166 sessions; 34 sessions (2.9%) differed by more than 5 bpm.

**Median absolute error of 0 bpm.** Predicted and reference heart rates are maxima of periodograms over the same frames, with the FFT length set to the next power of two. Both therefore lie on a grid of 60·fs/nfft bpm, for example 0.44 bpm for a 3,328-frame stationary window and 1.76 bpm for a 640-frame rotation window. Every absolute error is a multiple of this spacing, and an error of 0 means both fell in the same bin.

## Licence

Code in this repository: MIT (`LICENSE`). `third_party/rPPG-Toolbox` keeps its own licence (`LICENSES.md`, `THIRD_PARTY_NOTICES.md`). The dataset is distributed under its own licence.

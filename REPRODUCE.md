# Reproducing the experiments

For offline results only, see the [CPU quick start](README.md#quick-reproduction-on-cpu). The following instructions cover model evaluation and training.

Run commands from the repository root. A fresh checkout is recommended for each input version. Use a short path on Windows. Keep Python assertions enabled. The tested environment used Python 3.12, PyTorch 2.11.0 with CUDA 12.8 and a 16 GB GPU. Install matching GPU wheels before `python -m pip install -r requirements.txt`. The fixed requirements describe the experimental environment. CUDA is needed for training and full evaluation. Allow tens of GB of scratch space in addition to the datasets and optional baselines.

## 1. Obtain the inputs

Use each provider's terms and retain the original file names. The folder passed to `--raw` has the layout below. Environment variables in the last column can override individual paths. Set them again for later commands if using custom locations. Relative overrides resolve from the repository root.

| Public source | Paths below the raw folder | Override |
|---|---|---|
| [NMED-T](https://purl.stanford.edu/jn859kj8079) | `dataset/NMED-T/*_raw.mat`, 40 raw 1 kHz HDF5 sessions with X, fs and DIN_1 | `NMED_SONGS` |
| [MUSIN-G](https://openneuro.org/datasets/ds003774) | `dataset/musin-g/sub-001/ses-01/eeg/...` through sub-010, sessions 01–12. Include the EEGLAB data files and `Code/ESongs/1.esh.wav` through `12.esh.wav` | `MUSIN_ROOT`, `MUSIN_SONGS` |
| [DTU](https://zenodo.org/records/1199011) | `DTU/DATA_preproc/S1_data_preproc.mat` through S18 and stimulus WAVs directly under `DTU/AUDIO/` | `DTU_PREPROC`, `DTU_AUDIO` |
| [KUL v2.0](https://zenodo.org/records/4004271) | `KUL/official_4004271/S1.mat` through `S16.mat`, publisher files checked by MD5 | `KUL_EEG` |
| [Duet](https://zenodo.org/records/17639963) | Extract `data set.zip` under `Duet/`. Each NH1–NH8 and CI01–CI08 directory must contain EEG, target and interferer folders with 16 trials each | `DUET_ROOT` |

`protocol/` contains fixed public-stimulus derivatives, target matrices, channel groups, clip order and the audited MUSIN-G start times. Treat them as inputs. The two music CLAP matrices and caption targets are the ones used for distillation. DTU and Duet embeddings are keyed to the original stimulus order. The time branch uses four-band spectral flux. The stored NMED-T flux came from the reference songs and the stored KUL flux from the 8 kHz dry tracks. Leave `KUL_AUDIO` unset to use the latter. To substitute the exact dry WAVs, point it at the eight `part*_dry.wav` files. The EEG loader uses the eight non-repetition trials. MUSIN-G uses the ten-listener cohort in the manuscript. Leave `AUDITORY_EEG_MUSIN_FULL` unset.

**KUL version and timing.** The archived experiments use the publisher's v2.0 EEG files (Zenodo record 4004271); [the loader](paper/five/kul.py) checks the MD5 of all 16 subject files. The authors previously checked the temporal correspondence of the EEG and audio used in this analysis and found them approximately aligned. EEG and acoustic windows use the corresponding nominal start times (2 s plus the window offset). This is not a claim of sample-exact synchronization. On 17 July 2026, the dataset providers announced [v2.1](https://zenodo.org/records/21415059), correcting a reported 70 ms EEG–stimulus misalignment. The stimulus ZIP has the same published checksum in both versions, while the EEG checksums differ. Use v2.0 without an extra offset correction to reproduce the archived inputs and results; do not silently substitute v2.1 or disable the checksum checks. An analysis with the updated files would be a separate input-version experiment, not a reproduction of the archived run. No effect on decoding scores is asserted here.

The original NMED-T experimental waveforms were not available. The reference MP3s cannot establish sample-level identity to those stimuli. `protocol/task_audio_sources.csv` records the reference checksums. The distributed derivatives avoid requiring these recordings for the primary analyses. No raw EEG is included.

## 2. Train and test

```sh
python reproduce.py smoke
python reproduce.py prepare --raw /path/to/raw
python reproduce.py evaluate
python reproduce.py compare
python reproduce.py train
python reproduce.py evaluate --trained
python reproduce.py compare
```

- `smoke` checks the SHA-256 of each released checkpoint, loads the model strictly and runs an artificial episode through all experts, the loss and backpropagation on CPU.
- `prepare` builds data under `tmp/`. Run `python reproduce.py prepare --dry-run` to see the ordered commands. Recover from an interruption with `--from-step N` after checking the previous steps succeeded. Some scripts reuse existing intermediates. After changing source files, code or protocol, start in a clean checkout. A partial cache from a different run can invalidate results.
- The first music pass follows the frozen initializer's trigger clock. For the final NMED-T experiment the loader independently derives the physical onset from the first D128 click minus 1,000 samples. It checks 200 onsets, 9,600 windows, labels and disjoint support/test IDs. It rebuilds both the 82-channel 200 Hz model input and the 128-channel 125 Hz comparison input. The reference hashes of these arrays are under `source_inputs.inputs.input_hashes` in the [manifest](paper/five/fair_ab/checkpoints/manifest.json). The historical timing JSON and the current event audit use different serializations.
- `train` runs all three seeds (2026–2028) for 18 epochs from the same four-corpus initialization. Each epoch samples two rounds of task episodes with support sizes 60 or 120. The middle split selects the lowest weighted cross-entropy checkpoint. NH and CI each count half a dataset. Weights and histories go to `tmp/fair_ab/joint_SEED.pt` and `.json`. Published checkpoints and training logs stay untouched.
- `evaluate` defaults to `paper/five/fair_ab/checkpoints/`. `--trained` switches to all three local fits. Each invocation replaces the previous **generated** predictions and tables. Save them elsewhere if both versions are needed. Calibration fits the readout on support only, with separate ear maps for Duet. The network stays frozen. All covariance inputs belong to S. The masked gate renormalizes over retained experts.
- The last step of `evaluate` writes Table 4 to `paper/five/tables/4.csv` and stores `trial_predictions.csv.gz` and `trial_support.csv.gz` under `paper/five/fair_ab/`. Fold 0 uses the first Table 3 draw. The other folds exclude paired KUL materials (two folds) or Duet trials (four folds) from calibration. Each fit uses 120 windows, balanced by label and ear mapping. Pool held-out predictions before computing balanced accuracy per listener and seed. Average over seeds, then use paired listener differences for 10,000 bootstrap resamples, exact two-sided sign flips and Holm correction across the three groups.
- `compare` checks the keys, labels and predictions for all seven masks, all own/other calibration budgets and both Table 4 conditions. It also compares the ordered calibration window IDs for every trial split. It exits nonzero on a difference. Small floating point variations can affect boundary decisions on other GPUs. The script reports each mismatch count and never substitutes archive values.

## 3. Find the outputs

All output paths below are relative to `paper/five/`.

| Analysis | Generated files |
|---|---|
| Table 2 joint, Table 3 | `fair_ab/B_joint.csv.gz`, `fair_ab/B_branch.csv.gz`, `tables/branch_accuracy_pct.csv`, `tables/branch_loss_pp.csv` and `tables/branch_paired.csv` |
| Figures 3 and 4 | `fair_ab/calibration_*.csv.gz` and `origin/Fig3.csv`, `Fig4.csv`, `Fig4_XY.csv` with listener and source tables |
| Table 1 and Figure 5 | `tables/sensor_controls_pct.csv`, `csp_controls_pct.csv`, `offsets_pct.csv` after the auxiliary stage |
| Benchmark arms | `pooled/` for within-corpus training, `fair_ab/selected_*` for support-only fits, `tables/benchmark_pct.csv` or `tables/benchmark_eeg_pct.csv` |
| Music descriptions | `attributes.csv`, `examples.csv` and `*_beams.json` |

The split is [fixed](paper/five/pooled/split.csv.gz). Early windows train the shared model. The middle segment validates it. Support draws use non-test windows. The first 120-window draw corresponds to ten minutes. The 4,440 late test windows remain fixed across the 57 budget points. For balanced accuracy, average class recalls within listener and seed, then average seeds and listeners. Do not substitute pooled hit rates, especially on DTU.

## 4. Additional analyses and pretraining

All stages assume `prepare` has finished. The primary model starts with published trained components. The final training command fits the five-corpus network, including the branch router. It does not initialize every component from random weights.

- `python reproduce.py teachers` fits seed 0 of each native music teacher separately under `tmp/teachers/`. This uses the supplied CLAP targets and a block split. The teacher output directories must be empty. `python reproduce.py parent` runs the native Pioneer, personal-objective and complete-spatial stages under `tmp/parent_refit/` using the prepared teacher inputs. These independent experiments do not silently change the pinned weights used by the main pipeline.
- `python reproduce.py auxiliary` uses the original five-corpus checkpoint set under `paper/five/checkpoints/` for Table 1A, S1 input controls, physical mirror interpolation, alternative calibration, held recordings and Duet offsets. Table 1B uses two four-corpus backbones and a separate KUL transfer test. Intermediate decisions are in `windows.csv.gz`, `controls.csv.gz`, `zero_eeg.csv.gz`, `sensors.csv.gz`, `matched.csv.gz` and `duet_pairs.csv`. For Duet shifts, condition 5 is zero seconds. Inspect model T separately from joint. The identity and zero-input tests keep real calibration windows. The earlier music clock is preserved for these analyses.
- For a fresh fit of the original five-corpus protocol, run `python paper/five/study.py joint` **in a separate checkout** after preparation. This legacy entry point replaces that checkout's original auxiliary checkpoints. The corrected `train` command leaves both checkpoint sets intact.
- `python reproduce.py replay` runs only the first auxiliary step. Run it before `python reproduce.py language` if skipping `auxiliary`. Place the [BART base](https://huggingface.co/facebook/bart-base) config and tokenizer files in `models/bart-base-tokenizer/` and [LP-MusicCaps](https://huggingface.co/Ostixe360/lp-music-caps) `model.safetensors` under `models/lp-music-caps/`. Override `EEG_MODELS` for a different parent directory. The four-epoch BART readout produces two beams per example, then scores the direct attributes, constrained descriptions and song-lookup control.
- `python reproduce.py supplement` runs the S1 support-only comparison after `auxiliary`. Supply LaBraM and PCRNet as below. The 120-window draw and earlier backbone are intentional. S1 PCRNet uses a 16-component CSP adapter and differs from the native-rate one-second arm.

## 5. Third-party comparisons

Use the authors' releases under their respective terms. Source adapters check pinned contents before loading external code. Only load trusted code and checkpoints. Run `evaluate` with the published checkpoints before comparison to reproduce the paper's model column.

| Input | Location |
|---|---|
| [LaBraM](https://github.com/935963004/LaBraM) | `LABRAM_HOME` defaults to `models/LaBraM-main`. Include `modeling_finetune.py` and `checkpoints/labram-base.pth`. Use the original LF source. |
| [PCRNet](https://github.com/SunshineGreeny/PCRNet) | Set `PCRNET_SOURCE` to [the authors’ pinned model.py](https://github.com/SunshineGreeny/PCRNet/blob/0c4ab30629fa06214b2c1ad5aa670bc01bd31681/model.py) saved as `external/pcrnet_official.py`. |
| [PredANN++](https://github.com/ShogoNoguchi/PredANNpp/tree/69ad31806249841465db45094a4f6f3059537b6a), [SongCNN](https://github.com/byteB8/es606/tree/c6f66e1870111b7dc7fc8083323d3fc943ff1e8c), [PredANN](https://github.com/JURIUENO11/PredANN/tree/a4eaa2e41a3a8bebc81eb69b6a47f7481a2ae8f8) | Set `SONG_SOURCE` to the directory containing `PredANNpp/codes_3s`, `es606/src` and `PredANN/codes_3s`. Default is `tmp/five/inspect`. The last repository is only needed for paired PredANN. |
| Reference MP3s for paired PredANN only | Supply the matching stereo 44.1 kHz files under `NMED_SONGS/Music/`. Names are in `protocol/nmedt/song_mapping.json`. An optional local `NMED_SONGS/song_mapping.json` can rename files. The checksums must still match. |
| Experiment A author checkpoints | Provide `papp42.ckpt`, `MuQ.ckpt`, `Surprisal-ctx16.ckpt` and `Entropy-ctx16.ckpt` in `tmp/five/`. See [required hashes](paper/five/predann_audit.py). |

- `python reproduce.py eeg-baselines` runs the EEG-only comparisons. LaBraM, EEGNet and SVM cover all groups. PCRNet uses one-second decisions on DTU and KUL, SongCNN covers both music datasets and PredANN++ uses three-second crops on NMED-T. PredANN++ runs 3,500 epochs per seed. This stage can take much longer than joint training. It omits paired PredANN and makes no estimate for that missing row.
- `python reproduce.py baselines` includes three-second PredANN with reference audio. It computes support-only training and, separately, within-corpus training with validation-selected fixed and calibrated readouts. Both use identical late test IDs. Check `tmp/pooled_v1/` and `tmp/fair_ab/` for logs and partial results. Rerunning resumes completed fits. `fixed`, `calibrated` and `personal_only` in the exported table denote different protocols. The shared model has a calibrated score only.
- `python reproduce.py original` follows `baselines` for the separate stratified Experiment A. The 5,600 validation decisions are not the chronological test set. To evaluate just the author checkpoints without the reference MP3s, run `python paper/five/predann_audit.py evaluate` after preparation.
- For S2 use the [pinned MindMix checkout](https://github.com/CookieMikeLiu/MindMix/tree/98445f368efcb161c638172501bd16f92d09a89d) and its environment. Cache the `facebook/wav2vec2-base` config. Supply the authors' `pretrain_fusion_checkpoints/best_model_loss_0.0909.pth` and `Dataset/{KUL,DTU}/paired_data/EEG_audio/S*.pkl` under a common root. Run `python paper/five/mindmix_control.py --code /path/to/source --root /path/to/root`. The audit compares candidate order and EEG input controls on KUL S1/S2 and DTU S1. It does not retrain MindMix.

## Release validation

On the authors' machine, raw NMED-T, MUSIN-G, DTU and KUL inputs were rebuilt. The two corrected NMED-T array hashes matched the experimental record. For Duet, stored 100 Hz windows and stimulus features were available, so raw EDF ingestion remains independently unverified. Both the published checkpoints and a fresh three-seed training run selected epochs 11, 11 and 12 and reproduced all 13,320 rows of full and masked predictions and 55,968 calibration rows exactly. This is a check on the tested environment, not a bitwise guarantee for other hardware. The CSP and sensor means and 44 offset means matched the archive to within 0.000001 percentage point. The music readouts, paired-listener and zero-input controls were also rerun. Experiment A reproduced all 5,600 PredANN validation decisions with the authors’ reference MP3 copies and the PredANN++ audit reproduced the archived author-checkpoint predictions. The main benchmark aggregation was checked using existing third-party predictions. The full third-party training grid was not repeated for this software release.

Run `python reproduce.py archive` to refresh the 21 CSVs under `tmp/archived_tables/` from the numerical archive. Table 4 is rebuilt from decisions and support IDs. S3 uses archived per-listener scores from the 19-channel ridge controls. Independent KUL transfer uses 96 archived scores from 16 listeners, three seeds and two folds. These two historical controls are aggregated separately from the five-corpus evaluation.

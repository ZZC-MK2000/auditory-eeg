# Auditory EEG decoding across five datasets

Train and evaluate the three-branch EEG decoder with listener calibration on NMED-T, MUSIN-G, DTU, KUL and Duet (NH and CI). The study uses 80 listener records, subject-specific support and chronologically later test windows. It measures **known-listener decoding**, not clinical effectiveness or generalization to new patients.

## Start here

Use Python 3.12 with matching CUDA builds of PyTorch and torchvision. The CPU smoke test needs only PyTorch. See [data layout, steps and external dependencies](REPRODUCE.md) before running preparation.

```sh
python -m pip install -r requirements.txt
python reproduce.py smoke
python reproduce.py prepare --raw /path/to/raw
python reproduce.py train
python reproduce.py evaluate --trained
python reproduce.py compare
```

After preparation, `python reproduce.py evaluate` uses the three released checkpoints directly. `compare` checks the most recent evaluation against the archived decisions. Neither training nor evaluation reads `data.zip`. The package includes fixed initializers, derived audio targets and split manifests. It excludes EEG recordings, waveforms and third-party model downloads. **The core model can be run without reference MP3s.** The paired PredANN tests require separately acquired reference audio. The original experimental NMED-T waveforms were unavailable.

## Code map

| Component | Implementation |
|---|---|
| Continuous EEG and event alignment | [Music](preprocess/music.py), [speech and Duet](preprocess/attention.py), [KUL](paper/five/kul.py), [NMED-T corrected clock](paper/five/fair_prepare.py) |
| CSP, CLAP alignment and frozen backbone | [Regional filters and teacher](code/auditory_encoder/train_music_caption_alignment.py), [joint backbone](ci_transfer/joint_known_listeners.py), [spatial features](ci_transfer/complete_spatial_model.py) |
| Final neural model | [Spectral tokens and temporal projection](ci_transfer/conditional_branch_moe.py), [three experts, task/listener router and loss](ci_transfer/unified_spatial_moe.py) |
| Personal adaptation | [RCMA](ci_transfer/rcma.py), [kernel construction](paper/icml/tasks/kernels.py), [episode inputs](paper/unified_moe/fit.py) |
| Five-corpus joint training | [Protocol](paper/five/study.py), [corrected final run](paper/five/fair_final.py), [optimizer and selection](paper/unified_moe/fit.py) |
| Test, ablation and calibration | [Inference](paper/five/fair_final_evaluate.py), [calibration replay](paper/five/calibration_replay.py), [head-to-head comparisons](paper/five/pooled_report.py) |

## Offline numerical verification

To check the archived predictions without raw files, CUDA or model downloads, install `numpy==2.5.3` and `pandas==3.0.6` and run `python -B verify.py --output tmp/archived_tables`. Assertions must be enabled. This path verifies the archived statistics independently of retraining.

## What is checked

| Results | Inputs in data.zip | Calculation |
| --- | --- | --- |
| Tables 1A and 1B | sensors, csp, kul_csp_listeners | Regional removal, matched random controls, hybrid versus global CSP and KUL transfer |
| Experiment A | experiment_A, A_PredANN_training | 5,600 overlapping three-second decisions on 400 validation blocks |
| Tables 2A–2C | split, branches, individual, pooled, short, training and alignment records | Time partitions, model selection, direct and calibrated decisions, 24 paired comparisons |
| Table 3 | branches | Six ablations and one difference of losses per group, 42 tests in total |
| Figures 3 and 4 | calibration, branches | Own versus other calibration, 57 duration points, agreement with all 13,320 ten-minute predictions |
| Figure 5 | offsets | Joint and temporal accuracy at 11 offsets, four NH–CI comparisons |
| Supplement S1 and S2 | s1 files, mindmix_control | Baselines, zero-input checks and candidate-order controls from recorded counts |
| Additional text results | attributes, duet_pairs, kul_exposure, sensors | Music attributes, constrained descriptions, matched listener pairs, recording exclusion and mirroring |

`scores.py` checks partitions and training logs and computes model comparisons. `verify.py` computes the remaining analyses and compares the results with the manuscript's numerical references in `data.zip/expected/`. The archive contains CSV files and one JSON metadata file. The scripts read it in memory and check its SHA-256 digest. The expected files are comparison targets only. The Fig. 5 reference stores the means. The export also supplies recomputed bootstrap bounds.

## Scoring and scope

- Preserve listener IDs as strings. Window keys are dataset, person and row. For PCRNet, segment identifies one of five one-second decisions within a five-second test window. Blank benchmark cells indicate untested combinations.
- The main score is balanced accuracy in percent. Average recalls over classes within each listener and seed, then average seeds and listeners. Experiment A and S2 use pooled correctness. Table 3 gives percentage-point losses. P, S and T denote spectral, spatial and temporal branches. Prediction columns name retained branches and drop columns name removed branches.
- Tables 2–3 and Figures 3–4 use the corrected NMED-T onset and the first archived calibration draw. The ten-minute point uses 120 labeled five-second windows. Other-listener scores average the separate alternative readouts for each target. Duration is cumulative labeled time across recordings. Intervals resample listeners 10,000 times conditional on the chosen calibration windows.
- Table 1A, S1, the music attributes, matched-pair, recording, mirror and offset controls retain their original evaluation runs. Table 1B uses a separate four-corpus design comparison. The Duet CI common-covariance score of 94.14% belongs to the earlier ten-draw comparison with 93.59% for the joint model. The corrected first-draw Table 2A joint score is 94.36%.
- Figures 1 and 2 describe the architecture. They contain no measured performance series.

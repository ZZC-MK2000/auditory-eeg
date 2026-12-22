# Auditory EEG decoding · numerical verification

This release recalculates results for NMED-T, MUSIN-G, DTU, KUL and Duet (NH and CI). It covers 80 listener records. It starts from archived predictions, listener scores, counts and training logs. It does not train networks or independently verify EEG preprocessing or inference.

## Run

Use Python 3.12 in a fresh environment. The commands below install the tested dependencies and run the checks offline once those dependencies are available.

```sh
python -m pip install numpy==2.5.3 pandas==3.0.6
python -B verify.py
```

To save the 16 recomputed tables as CSV, run `python -B verify.py --output results` with a new directory name. A failed check stops the run with a nonzero exit code. The scripts require Python assertions to be enabled.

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
- Figures 1 and 2 describe the architecture. They contain no measured performance series. Raw recordings, weights, manuscript prose and training infrastructure are outside this numerical verification release.

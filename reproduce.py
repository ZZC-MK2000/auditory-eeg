"""Run from a clean checkout. Each step is a separate, fail-fast Python process."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STEPS = {
    "smoke": ["preprocess/smoke"],
    "prepare": [
        "preprocess/music nmedt", "preprocess/music musin",
        "preprocess/attention dtu", "preprocess/attention duet", "kul",
        "ci_transfer/joint_four_data nmedt musin",
        "ci_transfer/prepare_native_pioneer nmedt musin",
        "preprocess/native dtu musin nmedt",
        "ci_transfer/p0_features", "paper/icml/tasks/extract --dataset @dataset",
        "paper/icml/tasks/kernels", "paper/icml/branch_moe/prepare @dataset",
        "paper/icml/branch_moe/other @dataset", "study prepare",
        "predann_audit prepare", "fair_prepare", "fair_verify", "fair_features",
    ],
    "parent": ["preprocess/parent"],
    "teachers": [
        f"code/auditory_encoder/train_music_caption_alignment --cache tmp/music_caption/{n} "
        f"--out tmp/teachers/{n} --arms regional_csp --seeds 0 --batch 96 "
        "--rank-loss correlation --split block --architecture moe --tasks both --song-target audio"
        for n in ("nmedt","musin")
    ],
    "train": ["fair_final"],
    "evaluate": ["fair_final_evaluate --ablate", "chapter_tables --joint",
                 "calibration_replay", "calibration_tables", "table4_replay"],
    "compare": ["preprocess/compare"],
    "replay": ["replay"],
    "auxiliary": ["replay", "probes", "matched", "donor", "sensors --null", "sensors",
                  "ci_transfer/p0_global_csp --music-only",
                  "ci_transfer/p0_regions --baseline --dataset @dataset",
                  "ci_transfer/p0_regions --global-csp global --dataset @dataset", "kul_csp",
                  "preprocess/controls"],
    "language": ["language", "language --score"],
    "supplement": ["baselines", "matched_models pcr", "matched_models labram", "supplement_tables"],
    "eeg-baselines": ["selected_alignment", "selected_models SVM EEGNet PCRNet SongCNN LaBraM PredANNpp",
                      "pooled_data", "pooled_queue --eeg-only", "benchmark_tables --eeg-only"],
    "baselines": ["selected_alignment", "selected_models SVM EEGNet PCRNet SongCNN LaBraM PredANNpp PredANN",
                  "pooled_data", "pooled_queue", "benchmark_tables"],
    "original": ["predann_audit evaluate", "selected_predann_a", "selected_report"],
    "archive": ["./verify --output tmp/archived_tables --refresh"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=STEPS, nargs="?", default="archive")
    ap.add_argument("--raw", type=Path, default=ROOT/"raw")
    ap.add_argument("--from-step", type=int, default=1, help="1-based index from --dry-run")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--trained", action="store_true", help="evaluate local retraining, not release weights")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Python assertions must be enabled")
    if args.trained and args.stage!="evaluate":
        ap.error("--trained only applies to evaluate")
    raw = args.raw.resolve()
    env = os.environ.copy()
    for k,v in dict(NMED_SONGS=raw/"dataset/NMED-T", MUSIN_ROOT=raw/"dataset/musin-g",
                    DTU_PREPROC=raw/"DTU/DATA_preproc", DTU_AUDIO=raw/"DTU/AUDIO",
                    DUET_ROOT=raw/"Duet", KUL_EEG=raw/"KUL/official_4004271").items():
        env.setdefault(k,str(v))
    env.setdefault("MUSIN_SONGS",str(Path(env["MUSIN_ROOT"])/"Code/ESongs"))
    env.update(PYTHONUTF8="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2",
               EEG_RETRAINED=str(int(args.trained)))
    steps = STEPS[args.stage]
    if not 1 <= args.from_step <= len(steps):
        ap.error("Invalid step number")
    for i,item in enumerate(steps,1):
        if i < args.from_step:
            continue
        name,*options = item.split()
        path = (name if "/" in name else "paper/five/"+name)+".py"
        if not (ROOT/path).is_file():
            raise FileNotFoundError(path)
        cmd = [sys.executable,"-B","-u",path,*[str(raw/"dataset") if v=="@dataset" else v for v in options]]
        print(f"[{i}/{len(steps)}]",subprocess.list2cmdline(cmd),flush=True)
        if not args.dry_run:
            subprocess.run(cmd,cwd=ROOT,env=env,check=True)


if __name__=="__main__":
    main()

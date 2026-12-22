"""Re-evaluate the published multimodal_real scoring function, without fine-tuning.
Use trusted local inputs only. Store aggregate counts, no EEG, audio or participant files.
"""

from pathlib import Path
import sys, os, json, hashlib, argparse
import numpy as np
import torch
import pandas as pd

SRC = "98445f368efcb161c638172501bd16f92d09a89d"
FILES = {
    "universal_models.py": "a60639fc2aee22fabf90207628f62e0743975683465ea57f9538873af50ca461",
    "universal_trainer.py": "431fafb01c1d68d8a28a4fad3641ce1e4606deb4a1c30a290e486cf13d46a49d",
    "universal_eeg_finetune.py": "2e388b92d3cd40d3a2edf3d0cd8251b51ea6481a52508de004e19adebc7a6a88",
    "modeling_finetune_2.py": "2b27918d7836fe4c03ee20f492d2a9faa8c629fd22d16884a9b21550f7711e65",
    "utils.py": "d405673570ffd613fd515cf9e7f1eb03ad5b30657693ce97da92e71debd8b9c1",
}
WEIGHT = "fe2603e3ee2c95fa2e1e012710a2774e70b6dd5582560773aafd20b295f15026"
D = Path(__file__).resolve().parent


def build(code, root):
    for file, digest in FILES.items():
        b = (code / file).read_bytes()
        assert digest in [
            hashlib.sha256(v).hexdigest()
            for v in [b, b.replace(b"\r\n", b"\n"), b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")]
        ], file
    path = root / "pretrain_fusion_checkpoints/best_model_loss_0.0909.pth"
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    assert h.hexdigest() == WEIGHT
    sys.path.insert(0, str(code))
    from universal_eeg_finetune import EEGEncoder
    from universal_models import MultimodalRealModel
    from universal_trainer import MultimodalRealTrainer
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = ck["args"]
    args.finetune = ""
    device = torch.device("cuda")
    cfg = Wav2Vec2Config.from_pretrained("facebook/wav2vec2-base", local_files_only=True)
    model = MultimodalRealModel(EEGEncoder(args, device), Wav2Vec2Model(cfg), fusion_method="calra")
    state = {
        k.replace("eeg_model.", "eeg_encoder.").replace("audio_model.", "audio_encoder."): v
        for k, v in ck["model_state_dict"].items()
    }
    missing, extra = model.load_state_dict(state, strict=False)
    assert all(k.startswith(("classifier.", "clip_loss.")) for k in missing + extra), (missing, extra)
    print("Loaded", len(state), missing, extra, flush=True)
    return MultimodalRealTrainer(model.to(device).eval(), device, args)


@torch.inference_mode()
def audit(trainer, df, dataset, person, batch=16):
    model = trainer.model
    # Capture both query vectors, without changing the released computation.
    pairs = []
    hook = model.fusion_module.register_forward_hook(lambda module, inputs, output: pairs.append(output))
    rows = []
    for mode in ("real", "zero", "shuffle"):
        rng = np.random.default_rng(2026)
        records = []
        for start in range(0, len(df), batch):
            sub = df.iloc[start : start + batch]

            def tensor(key):
                return torch.as_tensor(np.stack(sub[key].to_numpy()), dtype=torch.float32, device="cuda")

            x, a, b = (
                tensor("eeg"),
                tensor("target_audio"),
                tensor("negetive_audio" if "negetive_audio" in df else "negative_audio"),
            )
            assert len(x) > 1 and (a != b).flatten(1).any(1).all()
            if mode == "zero":
                x = torch.zeros_like(x)
            if mode == "shuffle":
                perm = rng.permutation(len(x))
                x = x[perm][np.roll(np.arange(len(x)), 1)][np.argsort(perm)]
            pairs.clear()
            hit, total, _, prediction, labels = trainer._evaluate_contrastive(x, a, b)
            assert len(pairs) == 2 and np.all(labels == 1) and total == len(x)
            (qa, aa), (qb, ab) = pairs

            def score(q, t):
                return model.clip_loss.get_scores(q, t).diagonal()

            def prob(q, t):
                return model.clip_loss.get_probabilities(q, t).diagonal()

            direct = prob(qa, aa) > prob(qa, ab)
            reverse = prob(qb, aa) > prob(qb, ab)
            symmetric = score(qa, aa) > score(qb, ab)
            assert all(torch.isfinite(v).all() for v in [qa, aa, qb, ab])
            assert hit == int(direct.sum()) and np.array_equal(direct.cpu().numpy(), prediction)
            # Counterbalance the candidate supplied first, then recover choice of true target.
            mask = torch.arange(len(x), device="cuda") % 2 == 0
            first = torch.where(mask[:, None], a, b)
            second = torch.where(mask[:, None], b, a)
            _, _, _, choice, _ = trainer._evaluate_contrastive(x, first, second)
            balanced = torch.as_tensor(choice, device="cuda").bool() == mask
            records.append(
                torch.stack([direct, reverse, balanced, symmetric, score(qa, aa) > score(qa, ab)], 1)
                .cpu()
                .numpy()
            )
        values = np.concatenate(records)
        row = dict(
            dataset=dataset,
            person=person,
            mode=mode,
            n=len(df),
            batch=batch,
            **dict(
                zip(
                    [
                        "released",
                        "distractor_query",
                        "balanced_order",
                        "symmetric_logit",
                        "target_query_logit",
                    ],
                    values.sum(0).tolist(),
                )
            )
        )
        rows.append(row)
        print(row, flush=True)
    hook.remove()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(2026)
    tr = build(args.code, args.root)
    data = []
    for n, p in [("KUL", "S1"), ("KUL", "S2"), ("DTU", "S1")]:
        frame = pd.read_pickle(args.root / "Dataset" / n / "paired_data/EEG_audio" / (p + ".pkl"))
        data.extend(audit(tr, frame, n, p))
    (D / 'tables').mkdir(exist_ok=True)
    pd.DataFrame(data).to_csv(D / "tables/mindmix_control.csv", index=False)

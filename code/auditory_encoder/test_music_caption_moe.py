"""Guardrails for the dual-task auditory EEG mixture of experts."""

import unittest

import numpy as np
import torch

from build_nmedt_attribute_targets import signal_features
from spatial_spectral import BANDS
from train_music_caption_alignment import (
    N_FILTERS, MusicCaptionEncoder, build_song_reference, evaluate, make_splits,
)


class MusicCaptionMoeTests(unittest.TestCase):
    def make_model(self, architecture="moe", tasks=("song", "caption")):
        filters = torch.eye(32)
        return MusicCaptionEncoder(filters, sample_rate=200, n_tokens=5, dropout=0.0,
                                   architecture=architecture, tasks=tasks, expert_width=32)

    def test_shared_default_matches_legacy_parameter_names(self):
        model = self.make_model("shared", ("caption",))
        self.assertIn("head.1.weight", model.state_dict())
        self.assertFalse(hasattr(model, "moe"))
        tokens, pooled, embedding = model(torch.randn(3, 5, N_FILTERS * len(BANDS)))
        self.assertEqual(tokens.shape, (3, 5, 128))
        self.assertEqual(pooled.shape, (3, 128))
        self.assertEqual(embedding.shape, (3, 512))
        self.assertTrue(torch.allclose(embedding.norm(dim=-1), torch.ones(3), atol=1e-6))

    def test_moe_routes_both_tasks_and_gradients_reach_experts(self):
        torch.manual_seed(9)
        model = self.make_model()
        features = torch.randn(6, 5, N_FILTERS * len(BANDS))
        outputs = model.forward_tasks(features, model.tasks)
        self.assertEqual(set(outputs), {"song", "caption"})
        self.assertEqual(outputs["song"][0].shape, (6, 5, 128))
        tokens = model.encode_tokens(features)
        for task in model.tasks:
            _, weights = model.moe.route(tokens, task)
            self.assertEqual(weights.shape, (6, 2))
            self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(6), atol=1e-6))
        loss = sum(output[2].square().mean() for output in outputs.values())
        loss.backward()
        for name in ("moe.experts.shared.up.weight", "moe.experts.song.up.weight",
                     "moe.experts.caption.up.weight", "moe.gates.song.weight", "moe.gates.caption.weight",
                     "heads.song.1.weight", "heads.caption.1.weight"):
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertTrue(torch.isfinite(gradient).all(), name)
            self.assertGreater(float(gradient.abs().sum()), 0, name)

    def test_moe_checkpoint_round_trip_and_gate_diagnostics(self):
        model = self.make_model().eval()
        features = torch.randn(4, 5, N_FILTERS * len(BANDS))
        config = {"architecture": model.architecture, "tasks": model.tasks, "expert_width": 32}
        restored = self.make_model().eval()
        restored.load_state_dict(model.state_dict())
        for task in model.tasks:
            expected = model(features, task=task)
            actual = restored(features, task=task)
            for left, right in zip(expected, actual, strict=True):
                self.assertTrue(torch.allclose(left, right, atol=1e-6))
        stats = restored.gate_statistics(features)
        self.assertEqual(set(stats), {"song", "caption"})
        for task in model.tasks:
            self.assertAlmostEqual(sum(stats[task]["mean_weights"]), 1.0, places=6)
            self.assertGreaterEqual(stats[task]["effective_experts"], 1.0)
            self.assertLessEqual(stats[task]["effective_experts"], 2.0)
        self.assertEqual(config["architecture"], "moe")

    def test_dual_task_evaluation_keeps_separate_metrics_and_ranks(self):
        torch.manual_seed(4)
        model = self.make_model().eval()
        features = torch.randn(4, 5, N_FILTERS * len(BANDS))
        clip = torch.arange(4)
        subject = torch.zeros(4, dtype=torch.long)
        songs = torch.tensor([1, 1, 2, 2])
        starts = torch.tensor([0, 5, 0, 5])
        captions = torch.arange(4)
        text = torch.randn(4, 512)
        reference = build_song_reference(text, torch.tensor([1, 2, 3]), torch.arange(3))
        result = evaluate(model, features, torch.arange(4), clip, subject, text, songs, starts,
                          captions, window=5, song_reference=reference, tasks=model.tasks)
        self.assertEqual(set(result["real"]), {"song", "caption"})
        self.assertIn("song_pooled", result["rank"])
        self.assertIn("caption_pooled", result["rank"])
        self.assertEqual(set(result["gates"]), {"song", "caption"})

    def test_block_split_keeps_each_window_in_one_temporal_segment(self):
        songs = np.repeat(np.arange(21, 31), 12)
        rows = np.concatenate([np.column_stack((np.full(len(songs), subject), np.arange(len(songs))))
                               for subject in range(2)])
        splits = make_splits({"subjects": ["a", "b"]}, rows, songs, "block")
        self.assertEqual({name: len(indices) for name, indices in splits.items()},
                         {"train": 180, "val": 20, "test_block": 40})
        np.testing.assert_array_equal(np.sort(np.concatenate(list(splits.values()))), np.arange(len(rows)))
        for subject in range(2):
            for song in range(21, 31):
                for name, expected in (("train", 9), ("val", 1), ("test_block", 2)):
                    selected = splits[name]
                    count = ((rows[selected, 0] == subject) & (songs[rows[selected, 1]] == song)).sum()
                    self.assertEqual(count, expected)
                self.assertEqual(set(splits["test_block"][(rows[splits["test_block"], 0] == subject)
                                                         & (songs[rows[splits["test_block"], 1]] == song)] % 12), {10, 11})

    def test_audio_and_text_song_targets_remain_separate(self):
        songs = torch.tensor([21, 21, 22, 22])
        text = torch.eye(4)
        audio = torch.eye(4)[[2, 3, 0, 1]]
        text_ids, text_prototypes = build_song_reference(text, songs, torch.arange(4))
        audio_ids, audio_prototypes = build_song_reference(audio, songs, torch.arange(4))
        self.assertTrue(torch.equal(text_ids, audio_ids))
        self.assertFalse(torch.allclose(text_prototypes, audio_prototypes))

    def test_signal_attributes_separate_low_and_high_frequency_timbres(self):
        time = np.arange(5 * 16000) / 16000
        low = signal_features(np.sin(2 * np.pi * 100 * time).astype(np.float32))
        high = signal_features(np.sin(2 * np.pi * 5000 * time).astype(np.float32))
        self.assertGreater(high[1], low[1])
        self.assertGreater(low[2], high[2])
        self.assertTrue(np.isfinite(np.stack((low, high))).all())

    def test_caption_tokens_switch_between_shared_and_routed_outputs(self):
        torch.manual_seed(12)
        model = self.make_model().eval()
        features = torch.randn(4, 5, N_FILTERS * len(BANDS))
        shared = model.caption_tokens(features, routed=False)
        routed = model.caption_tokens(features, routed=True)
        self.assertEqual(shared.shape, routed.shape)
        self.assertFalse(torch.allclose(shared, routed))
        self.assertTrue(torch.allclose(shared, model.encode_tokens(features)))

    def test_invalid_task_or_architecture_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_model(tasks=("song", "song"))
        with self.assertRaises(ValueError):
            MusicCaptionEncoder(torch.eye(32), 200, 5, architecture="unknown")


if __name__ == "__main__":
    unittest.main()

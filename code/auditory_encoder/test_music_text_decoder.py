"""Tests for controlled EEG-to-text attribute descriptions."""

import unittest

import numpy as np
import torch

from train_music_text_decoder import EEGTextProjector, PHRASES, canonical_text, parse_attributes


class MusicTextDecoderTests(unittest.TestCase):
    def test_attribute_sentence_round_trip(self):
        names = list(PHRASES)
        labels = np.array([1, 0, 1, 0, 1], dtype=np.int8)
        text = canonical_text(labels, names)
        np.testing.assert_array_equal(parse_attributes(text, names), labels)
        self.assertIn("dense rhythmic attacks", text)
        self.assertNotIn("bright timbre", text)

    def test_empty_attribute_sentence(self):
        names = list(PHRASES)
        labels = np.zeros(len(names), dtype=np.int8)
        text = canonical_text(labels, names)
        np.testing.assert_array_equal(parse_attributes(text, names), labels)
        self.assertIn("No listed", text)

    def test_projector_supports_ordered_and_pooled_tokens(self):
        projector = EEGTextProjector()
        self.assertEqual(projector(torch.randn(3, 5, 128)).shape, (3, 5, 768))
        self.assertEqual(projector(torch.randn(3, 128)).shape, (3, 1, 768))

    def test_parser_is_case_insensitive(self):
        names = list(PHRASES)
        parsed = parse_attributes("BRIGHT TIMBRE with PROMINENT BASS.", names)
        self.assertEqual(parsed.tolist(), [0, 1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main()

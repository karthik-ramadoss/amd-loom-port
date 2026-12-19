# Copyright 2026 AMD ROCm™ Software
# SPDX-License-Identifier: MIT

"""Independent scalar goldens for NemoChonk routing and ReLU-squared math."""

import math
import struct
import unittest


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bf16_round(value):
    raw = bits(value)
    absolute = raw & 0x7FFFFFFF
    high = raw >> 16
    if absolute > 0x7F800000:
        packed = high | 0x40
    else:
        packed = (raw + 0x7FFF + (high & 1)) >> 16
    return struct.unpack("<f", struct.pack("<I", (packed & 0xFFFF) << 16))[0]


def relu2(value):
    scaled = f32(f32(value) * f32(1.0 / 16.0))
    bounded = f32(f32(math.tanh(scaled)) * f32(16.0))
    rounded = bf16_round(bounded)
    positive = max(rounded, 0.0)
    return f32(positive * positive)


def route(logits, correction, top=10, scale=3.16):
    probabilities = [f32(1.0 / (1.0 + math.exp(-value))) for value in logits]
    scores = [
        f32(probability + bias) for probability, bias in zip(probabilities, correction)
    ]
    ids = sorted(range(len(scores)), key=lambda expert: (-scores[expert], expert))[:top]
    denominator = f32(sum(probabilities[expert] for expert in ids))
    weights = [
        f32(f32(probabilities[expert] / denominator) * f32(scale)) for expert in ids
    ]
    return ids, weights


class LatentRelu2GoldensTest(unittest.TestCase):
    def test_clamp_rounds_to_bf16_before_square(self):
        values = [-100.0, -0.125, -0.0, 0.125, 3.1415927, 100.0]
        expected_bits = [
            0x00000000,
            0x00000000,
            0x00000000,
            0x3C800000,
            0x411AB100,
            0x43800000,
        ]
        self.assertEqual([bits(relu2(value)) for value in values], expected_bits)
        # Squaring before the BF16 cast is intentionally a different contract.
        wrong = f32(f32(16.0 * math.tanh(f32(3.1415927 / 16.0))) ** 2)
        self.assertNotEqual(bits(relu2(3.1415927)), bits(wrong))

    def test_score_correction_does_not_change_selected_weights(self):
        logits = [0.0] * 512
        logits[7] = 2.0
        logits[8] = -2.0
        correction = [0.0] * 512
        correction[8] = 1.0
        correction[500] = 0.75
        ids, weights = route(logits, correction)
        self.assertEqual(ids[:4], [500, 8, 7, 0])
        self.assertLess(weights[1], weights[2])
        self.assertAlmostEqual(sum(weights), 3.16, places=5)

    def test_exact_ties_choose_lowest_expert_ids(self):
        ids, _ = route([0.0] * 512, [0.0] * 512)
        self.assertEqual(ids, list(range(10)))


if __name__ == "__main__":
    unittest.main()

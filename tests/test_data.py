import unittest

import torch

from data import create_next_token_examples


class TestCreateNextTokenExamples(unittest.TestCase):
    def test_creates_shifted_input_and_target_windows(self):
        token_ids = torch.tensor(
            [2, 1, 3, 1, 3, 1, 0],
            dtype=torch.long,
        )

        inputs, targets = create_next_token_examples(
            token_ids,
            context_length=4,
        )

        expected_inputs = torch.tensor(
            [
                [2, 1, 3, 1],
                [1, 3, 1, 3],
                [3, 1, 3, 1],
            ],
            dtype=torch.long,
        )
        expected_targets = torch.tensor(
            [
                [1, 3, 1, 3],
                [3, 1, 3, 1],
                [1, 3, 1, 0],
            ],
            dtype=torch.long,
        )

        self.assertTrue(torch.equal(inputs, expected_inputs))
        self.assertTrue(torch.equal(targets, expected_targets))
        self.assertEqual(inputs.shape, torch.Size([3, 4]))
        self.assertEqual(targets.shape, torch.Size([3, 4]))

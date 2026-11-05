import unittest

import torch

from model import SimpleLanguageModel, TokenAndPositionEmbedding


class TestTokenAndPositionEmbedding(unittest.TestCase):
    def test_outputs_vectors_for_each_token_position(self):
        input_ids = torch.tensor(
            [
                [2, 1, 3, 1],
                [1, 3, 1, 3],
                [3, 1, 3, 1],
            ],
            dtype=torch.long,
        )

        embedding_layer = TokenAndPositionEmbedding(
            vocab_size=5,
            embedding_size=8,
            max_context_length=4,
        )

        output_vectors = embedding_layer(input_ids)

        self.assertEqual(
            output_vectors.shape,
            torch.Size([3, 4, 8]),
        )

class TestSimpleLanguageModel(unittest.TestCase):
    def test_outputs_logits_for_each_token_position(self):
        input_ids = torch.tensor(
            [[2, 1, 2]],
            dtype=torch.long,
        )

        model = SimpleLanguageModel(
            vocab_size=5,
            embedding_size=2,
            max_context_length=3,
        )

        logits = model(input_ids)

        self.assertEqual(
            logits.shape,
            torch.Size([1, 3, 5]),
        )

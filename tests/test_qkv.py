import unittest

import torch

from attention import CausalSelfAttentionHead, QKVProjection

class TestQKVProjection(unittest.TestCase):
    def test_projects_each_token_into_query_key_and_value(self):
        token_vectors = torch.tensor([
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 3.0],
        ])
        layer = QKVProjection(embedding_size=3, head_size=2)

        queries, keys, values = layer(token_vectors)

        self.assertEqual(queries.shape, (2, 2))
        self.assertEqual(keys.shape, (2, 2))
        self.assertEqual(values.shape, (2, 2))

class TestCausalSelfAttentionHead(unittest.TestCase):
    def test_first_token_receives_its_own_value(self):
        token_vectors = torch.tensor([
            [2.0, 1.0, 0.0],
            [0.0, 1.0, 3.0],
        ])
        head = CausalSelfAttentionHead(embedding_size=3, head_size=2)

        output = head(token_vectors)
        values = head.projection.value(token_vectors)

        self.assertEqual(output.shape, (2, 2))
        torch.testing.assert_close(output[0], values[0])

    def test_batch_matches_individual_sequences(self):
        first = torch.tensor([[2., 1., 0.], [0., 1., 3.], [1., 0., 2.]])
        second = torch.tensor([[1., 1., 0.], [3., 0., 1.], [0., 2., 1.]])
        head = CausalSelfAttentionHead(embedding_size=3, head_size=2)

        batch = torch.stack([first, second])
        output = head(batch)

        self.assertEqual(output.shape, (2, 3, 2))
        torch.testing.assert_close(output[0], head(first))
        torch.testing.assert_close(output[1], head(second))
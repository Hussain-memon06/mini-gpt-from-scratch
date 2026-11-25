import unittest

import torch

from attention import QKVProjection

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
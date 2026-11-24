import unittest

import torch

from attention import attend_one_query, attend_queries, weighted_sum


class TestWeightedSum(unittest.TestCase):
    def test_equal_weights_average_the_vectors(self):
        value_vectors = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
        weights = torch.tensor([0.5, 0.5])

        result = weighted_sum(value_vectors, weights)

        torch.testing.assert_close(result, torch.tensor([4.0, 6.0]))

    def test_unequal_weights_change_each_vectors_contribution(self):
        value_vectors = torch.tensor([[2.0, 4.0], [6.0, 8.0]])
        weights = torch.tensor([0.75, 0.25])

        result = weighted_sum(value_vectors, weights)

        torch.testing.assert_close(result, torch.tensor([3.0, 5.0]))


class TestAttendOneQuery(unittest.TestCase):
    def test_combines_values_using_query_key_scores(self):
        query = torch.tensor([0.0, 1.0])
        keys = torch.tensor([[3.0, 1.0], [1.0, 4.0]])
        values = torch.tensor([[2.0, 4.0], [6.0, 8.0]])

        result = attend_one_query(query, keys, values)

        expected = torch.tensor([5.8103, 7.8103])
        torch.testing.assert_close(result, expected, atol=0.0001, rtol=0)


class TestAttendQueries(unittest.TestCase):
    def test_returns_one_output_per_query_in_order(self):
        queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        keys = torch.tensor([[3.0, 1.0], [1.0, 4.0]])
        values = torch.tensor([[2.0, 4.0], [6.0, 8.0]])

        result = attend_queries(queries, keys, values)

        expected = torch.tensor([[2.4768, 4.4768], [5.8103, 7.8103]])
        torch.testing.assert_close(result, expected, atol=0.0001, rtol=0)

    def test_causal_attention_blocks_future_positions(self):
        queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        keys = torch.tensor([[3.0, 1.0], [1.0, 4.0]])
        values = torch.tensor([[2.0, 4.0], [6.0, 8.0]])

        result = attend_queries(queries, keys, values, causal=True)

        expected = torch.tensor([[2.0, 4.0], [5.8103, 7.8103]])
        torch.testing.assert_close(result, expected, atol=0.0001, rtol=0)
    def test_scaling_changes_attention_weights(self):
        queries = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        keys = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
        values = torch.tensor([[1.0, 0.0], [0.0, 1.0]])

        unscaled = attend_queries(queries, keys, values)
        scaled = attend_queries(queries, keys, values, scaled=True)

        torch.testing.assert_close(
            unscaled, torch.tensor([[0.9820, 0.0180]]), atol=0.0001, rtol=0
        )
        torch.testing.assert_close(
            scaled, torch.tensor([[0.8808, 0.1192]]), atol=0.0001, rtol=0
        )
    
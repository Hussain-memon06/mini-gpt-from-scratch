import unittest

import torch

from attention import attend_one_query, weighted_sum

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
 
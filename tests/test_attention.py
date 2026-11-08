import unittest

import torch

from attention import weighted_sum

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

 
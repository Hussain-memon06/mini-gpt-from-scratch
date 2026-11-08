import torch

def weighted_sum(value_vectors, weights):
    return torch.matmul(weights, value_vectors)


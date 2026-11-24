import torch

def weighted_sum(value_vectors, weights):
    return torch.matmul(weights, value_vectors)

def attend_one_query(query, keys, value_vectors):
    scores = keys @ query
    weights = torch.softmax(scores, dim=0)
    return weighted_sum(value_vectors, weights)

def attend_queries(queries, keys, value_vectors, causal=False):
    scores = queries @ keys.T

    if causal:
        future_positions = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(future_positions, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ value_vectors
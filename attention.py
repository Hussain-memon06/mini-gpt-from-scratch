import torch

def weighted_sum(value_vectors, weights):
    return torch.matmul(weights, value_vectors)

def attend_one_query(query, keys, value_vectors):
    scores = keys @ query
    weights = torch.softmax(scores, dim=0)
    return weighted_sum(value_vectors, weights)

def attend_queries(queries, keys, value_vectors):
    outputs = []
    for query in queries:
        output = attend_one_query(query, keys, value_vectors)
        outputs.append(output)
    return torch.stack(outputs)
import torch

def weighted_sum(value_vectors, weights):
    return torch.matmul(weights, value_vectors)

def attend_one_query(query, keys, value_vectors):
    scores = keys @ query
    weights = torch.softmax(scores, dim=0)
    return weighted_sum(value_vectors, weights)

def attend_queries(queries, keys, value_vectors, causal=False, scaled=False):
    scores = queries @ keys.transpose(-2, -1)

    if scaled:
        key_size = keys.shape[-1]  # How many numbers are in one key?
        scores = scores / (key_size ** 0.5)  # ** 0.5 means square root

    if causal:
        future_positions = torch.ones_like(scores, dtype=torch.bool).triu(diagonal=1)
        scores = scores.masked_fill(future_positions, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return weights @ value_vectors

class QKVProjection(torch.nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.query = torch.nn.Linear(embedding_size, head_size, bias=False)
        self.key = torch.nn.Linear(embedding_size, head_size, bias=False)
        self.value = torch.nn.Linear(embedding_size, head_size, bias=False)

    def forward(self, token_vectors):
        queries = self.query(token_vectors)
        keys = self.key(token_vectors)
        values = self.value(token_vectors)
        return queries, keys, values

class CausalSelfAttentionHead(torch.nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.projection = QKVProjection(embedding_size, head_size)

    def forward(self, token_vectors):
        queries, keys, values = self.projection(token_vectors)
        return attend_queries(queries, keys, values, causal=True, scaled=True)

        
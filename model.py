import torch


class TokenAndPositionEmbedding(torch.nn.Module):
    def __init__(self, vocab_size, embedding_size, max_context_length):
        super().__init__()

        self.token_embedding = torch.nn.Embedding(
            vocab_size,
            embedding_size,
        )
        self.position_embedding = torch.nn.Embedding(
            max_context_length,
            embedding_size,
        )

    def forward(self, input_ids):
        sequence_length = input_ids.shape[1]

        position_ids = torch.arange(
            sequence_length,
            device=input_ids.device,
        )

        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(position_ids)

        return token_vectors + position_vectors


class SimpleLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size, embedding_size, max_context_length):
        super().__init__()

        self.embedding = TokenAndPositionEmbedding(
            vocab_size=vocab_size,
            embedding_size=embedding_size,
            max_context_length=max_context_length,
        )

        self.output_layer = torch.nn.Linear(
            in_features=embedding_size,
            out_features=vocab_size,
        )

    def forward(self, input_ids):
        combined_vectors = self.embedding(input_ids)
        logits = self.output_layer(combined_vectors)

        return logits
    
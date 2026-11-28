import torch
import torch.nn as nn


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        num_users,
        num_items,
        embedding_dim=64,
        hidden_dim=128,
    ):
        super().__init__()

        self.user_embedding = nn.Embedding(
            num_users, embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

        self.item_embedding = nn.Embedding(
            num_items, embedding_dim
        )

        self.item_tower = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

        nn.init.normal_(
            self.user_embedding.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.normal_(
            self.item_embedding.weight,
            mean=0.0,
            std=0.01,
        )

    def encode_users(self, user_ids):
        embeddings = self.user_embedding(user_ids)
        return self.user_tower(embeddings)

    def encode_items(self, item_ids):
        embeddings = self.item_embedding(item_ids)
        return self.item_tower(embeddings)

    def forward(self, user_ids, item_ids):
        user_vectors = self.encode_users(user_ids)
        item_vectors = self.encode_items(item_ids)

        return user_vectors, item_vectors

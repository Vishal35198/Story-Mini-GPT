import torch.nn as nn
import torch

class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config['vocab_size'], config['n_embd'])
        self.position_embedding = nn.Embedding(config['block_size'], config['n_embd'])
        self.dropout = nn.Dropout(config['dropout'])
        
    def forward(self, idx):
        B, T = idx.size()
        token_embeddings = self.token_embedding(idx)  # (B,T,C)
        
        # Position embeddings
        position = torch.arange(0, T, dtype=torch.long, device=idx.device)
        position_embeddings = self.position_embedding(position)  # (T,C)
        
        x = token_embeddings + position_embeddings
        x = self.dropout(x)
        return x
import torch.nn as nn
from .embeddings import Embeddings
from .block import Block
import torch

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Input embeddings
        self.embeddings = Embeddings(config)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([Block(config) for _ in range(config['n_layer'])])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(config['n_embd'])
        
        # Language model head
        self.lm_head = nn.Linear(config['n_embd'], config['vocab_size'], bias=False)
        
        # Weight tying
        self.token_embedding = self.embeddings.token_embedding
        
        # Initialize weights
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
            
    def forward(self, idx):
        B, T = idx.size()
        
        # Get embeddings
        x = self.embeddings(idx)
        
        # Forward through blocks
        for block in self.blocks:
            x = block(x)
            
        # Final layer norm
        x = self.ln_f(x)
        
        # Language model head
        logits = self.lm_head(x)
        
        return logits
    
    def configure_optimizers(self, train_config):
        # Create optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=train_config['learning_rate'],
            weight_decay=train_config['weight_decay']
        )
        return optimizer
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # Crop idx to the last block_size tokens
            idx_cond = idx if idx.size(1) <= self.config['block_size'] else idx[:, -self.config['block_size']:]
            # Get the predictions
            logits = self(idx_cond)
            # Focus only on the last time step
            logits = logits[:, -1, :] / temperature
            # Optionally crop probabilities to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = -float('Inf')
            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=-1)
            # Sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # Append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    
torch.tensor
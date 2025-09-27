import torch
import torch.nn as nn
# from torch.optim import AdamW
from torch.utils.data import DataLoader
from models.gpt import GPT
from utils.config import load_config, merge_configs
from utils.logger import setup_logging
from utils.data_loader import get_data_loader, read_from_file
from utils.tokenizer import CustomTokenizer
import os
import time
from tqdm import tqdm

def train():
    # Load configurations
    base_config = load_config('configs/tiny_model.yaml')
    train_config = load_config('configs/tiny_train.yaml')
    config = merge_configs(base_config, train_config)
    
    # Setup logging
    logger = setup_logging(config['logging'])
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Load data (in practice, you'd load your actual dataset here)
    # For demonstration, we'll create a random dataset
    tokenizer = CustomTokenizer()
    corpus = read_from_file("corpus.txt")
    tokenizer.build_vocab(corpus)
    encoded_text = tokenizer.encode(corpus)
    encoded_text = torch.tensor(encoded_text)

    # Create data loader
    train_loader = get_data_loader(encoded_text, config)
    
    # Initialize model
    model = GPT(config['model']).to(device)
    logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters())/1e6:.2f}M parameters")
    
    try:
        model.load_state_dict(torch.load('checkpoints/gpt_final.pt', map_location=device))
        logger.info("Loaded trained model weights")
    except FileNotFoundError:
        logger.warning("No trained model found, using randomly initialized weights")
    
    # Optimizer
    optimizer = model.configure_optimizers(config['training'])
    
    # Training loop
    model.train()
    iter_num = 0
    running_loss = 0.0
    start_time = time.time()
    
    while iter_num < config['training']['max_iters']:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            logits = model(x)
            B, T, C = logits.shape
            loss = nn.functional.cross_entropy(logits.view(B*T, C), y.view(B*T))
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['grad_norm_clip'])
            
            # Update parameters
            optimizer.step()
            
            # Logging
            running_loss += loss.item()
            if iter_num % config['logging']['log_interval'] == 0:
                avg_loss = running_loss / config['logging']['log_interval']
                elapsed = time.time() - start_time
                logger.info(f"Iter {iter_num}: loss {avg_loss:.4f}, {config['logging']['log_interval']/elapsed:.2f} iters/sec")
                running_loss = 0.0
                start_time = time.time()
                
            iter_num += 1
            if iter_num >= config['training']['max_iters']:
                break
    
    # Save model
    os.makedirs('checkpoints', exist_ok=True)
    torch.save(model.state_dict(), 'checkpoints/gpt_final.pt')
    logger.info("Training complete, model saved to checkpoints/gpt_final.pt")

if __name__ == '__main__':
    train()
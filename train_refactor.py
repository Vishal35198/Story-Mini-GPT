import os
import time
import logging
from typing import Dict, Any
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.gpt import GPT
from utils.config import load_config, merge_configs
from utils.logger import setup_logging
from utils.data_loader import get_data_loader, read_from_file
from utils.tokenizer import CustomTokenizer


class GPTScheduler:
    """Learning rate scheduler for GPT training"""
    def __init__(self, optimizer, warmup_steps: int, initial_lr: float):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.initial_lr = initial_lr
        self.step_num = 0
        
    def step(self):
        """Update learning rate based on current step"""
        self.step_num += 1
        lr = self.initial_lr * min(self.step_num ** -0.5, 
                                  self.step_num * self.warmup_steps ** -1.5)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr


class GPTTrainer:
    """Handles the complete training lifecycle for GPT model"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = self._setup_device()
        self.logger = setup_logging(config['logging'])
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.train_loader = None
        
        # Initialize everything
        self._setup_directories()
        self._load_data()
        self._init_model()
        self._init_optimizer()
        
    def _setup_device(self) -> torch.device:
        """Determine and return the appropriate device (CPU/GPU)"""
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    def _setup_directories(self):
        """Create necessary directories for checkpoints and logs"""
        Path(self.config['training']['checkpoint_dir']).mkdir(parents=True, exist_ok=True)
        
    def _load_data(self):
        """Load and preprocess training data"""
        self.logger.info("Loading and tokenizing data...")
        tokenizer = CustomTokenizer()
        corpus = read_from_file(self.config['data']['corpus_path'])
        
        # Build vocabulary and tokenize
        tokenizer.build_vocab(corpus)
        encoded_text = tokenizer.encode(corpus)
        encoded_text = torch.tensor(encoded_text, dtype=torch.long)
        
        # Create data loader
        self.train_loader = get_data_loader(
            encoded_text, 
            self.config
        )
        self.logger.info(f"Data loaded with {len(self.train_loader)} batches")
    
    def _init_model(self):
        """Initialize the GPT model"""
        model_config = self.config['model']
        self.model = GPT(model_config).to(self.device)
        
        # Log model details
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info(f"Model initialized with {total_params/1e6:.2f}M parameters "
                        f"({trainable_params/1e6:.2f}M trainable)")
        
        # Load checkpoint if available
        checkpoint_path = self.config['training'].get('checkpoint_path')
        if checkpoint_path and os.path.exists(checkpoint_path):
            try:
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                self.logger.info(f"Loaded model weights from {checkpoint_path}")
            except Exception as e:
                self.logger.warning(f"Failed to load checkpoint: {str(e)}")
    
    def _init_optimizer(self):
        """Initialize optimizer and learning rate scheduler"""
        self.optimizer = self.model.configure_optimizers(self.config['training'])
        optimizer_config = self.config['training']
        
        self.scheduler = GPTScheduler(
            self.optimizer,
            warmup_steps=optimizer_config['warmup_steps'],
            initial_lr=optimizer_config['learning_rate']
        )
    
    def _save_checkpoint(self, iter_num: int):
        """Save model checkpoint"""
        checkpoint_dir = self.config['training']['checkpoint_dir']
        checkpoint_path = os.path.join(checkpoint_dir, f"gpt_checkpoint_{iter_num}.pt")
        torch.save(self.model.state_dict(), checkpoint_path)
        
        # Also save the latest checkpoint separately
        latest_path = os.path.join(checkpoint_dir, "gpt_latest.pt")
        torch.save(self.model.state_dict(), latest_path)
        
        self.logger.info(f"Saved checkpoint at iteration {iter_num} to {checkpoint_path}")
    
    def _calculate_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Calculate cross-entropy loss"""
        B, T, C = logits.shape
        return F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
    
    def train_epoch(self, iter_num: int) -> int:
        """Train for one epoch and return updated iteration number"""
        self.model.train()
        running_loss = 0.0
        start_time = time.time()
        
        progress_bar = tqdm(self.train_loader, desc=f"Training (iter {iter_num})")
        for batch_idx, (x, y) in enumerate(progress_bar):
            x, y = x.to(self.device), y.to(self.device)
            
            # Forward pass
            logits = self.model(x)
            loss = self._calculate_loss(logits, y)
            
            # Backward pass and optimization
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 
                self.config['training']['grad_norm_clip']
            )
            
            self.optimizer.step()
            self.scheduler.step()
            
            # Update tracking variables
            running_loss += loss.item()
            
            # Log progress
            if iter_num % self.config['logging']['log_interval'] == 0:
                avg_loss = running_loss / self.config['logging']['log_interval']
                elapsed = time.time() - start_time
                self.logger.info(
                    f"Iter {iter_num}: loss {avg_loss:.4f}, "
                    f"lr {self.scheduler.optimizer.param_groups[0]['lr']:.2e}, "
                    f"{self.config['logging']['log_interval']/elapsed:.2f} iters/sec"
                )
                running_loss = 0.0
                start_time = time.time()
            
            # Save checkpoint periodically
            if iter_num % self.config['training']['checkpoint_interval'] == 0:
                self._save_checkpoint(iter_num)
            
            iter_num += 1
            progress_bar.set_postfix(loss=loss.item())
            
            if iter_num >= self.config['training']['max_iters']:
                break
                
        return iter_num
    
    def train(self):
        """Main training loop"""
        self.logger.info("Starting training...")
        iter_num = 0
        
        try:
            while iter_num < self.config['training']['max_iters']:
                iter_num = self.train_epoch(iter_num)
                
        except KeyboardInterrupt:
            self.logger.info("Training interrupted by user")
        except Exception as e:
            self.logger.error(f"Training failed: {str(e)}")
            raise
        
        # Save final model
        final_path = os.path.join(
            self.config['training']['checkpoint_dir'], 
            "gpt_final.pt"
        )
        torch.save(self.model.state_dict(), final_path)
        self.logger.info(f"Training complete. Final model saved to {final_path}")


def train():
    """Main training function"""
    try:
        # Load and merge configurations
        base_config = load_config('configs/tiny_model.yaml')
        train_config = load_config('configs/tiny_train.yaml')
        config = merge_configs(base_config, train_config)
        
        # Initialize and run trainer
        trainer = GPTTrainer(config)
        trainer.train()
        
    except Exception as e:
        logging.error(f"Training failed: {str(e)}")
        raise


if __name__ == '__main__':
    train()
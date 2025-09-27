import torch
from models.gpt import GPT
from utils.config import load_config, merge_configs
from utils.data_loader import read_from_file
from utils.logger import setup_logging
from utils.tokenizer import CustomTokenizer, SimpleTokenizer

def generate_text(prompt, model, tokenizer, max_new_tokens=100, temperature=1.0, top_k=None):
    # Encode the prompt
    input_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([input_ids], dtype=torch.long).to(next(model.parameters()).device)
    
    # Generate text
    generated_ids = model.generate(input_ids, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k)
    
    # Decode and return
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    return generated_text

def inference():
    # Load configurations
    base_config = load_config('configs/tiny_model.yaml')
    train_config = load_config('configs/tiny_train.yaml')
    config = merge_configs(base_config, train_config)
    
    # Setup logging
    logger = setup_logging(config['logging'])
    
    # Device setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Using device: {device}")
    
    # Initialize model
    model = GPT(config['model']).to(device)
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load('checkpoints/gpt_final.pt', map_location=device))
        logger.info("Loaded trained model weights")
    except FileNotFoundError:
        logger.warning("No trained model found, using randomly initialized weights")
    
    # Initialize tokenizer (in practice, use the same tokenizer used during training)
    # tokenizer = SimpleTokenizer()
    # # For demo purposes, we'll create a dummy vocabulary
    # tokenizer.vocab = {str(i): i for i in range(config['model']['vocab_size'])}
    # tokenizer.ids_to_tokens = [str(i) for i in range(config['model']['vocab_size'])]
    tokenizer = CustomTokenizer()
    corpus = read_from_file("corpus.txt")
    tokenizer.build_vocab(corpus)
    encoded_text = tokenizer.encode(corpus)
    encoded_text = torch.tensor(encoded_text)
    
    # Generate some text
    model.eval()
    prompt = "One day, a little girl named Lily found a needle in her room"
    generated_text = generate_text(
        prompt, 
        model, 
        tokenizer,
        max_new_tokens=200,
        temperature=0.8,
        top_k=40
    )
    
    print("\nGenerated Text:")
    print(generated_text)

if __name__ == '__main__':
    inference()
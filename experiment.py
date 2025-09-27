import torch
# class SimpleTokenizer:
#     def __init__(self):
#         self.vocab = {"<pad>": 0, "<unk>": 1}
#         self.idx_to_token = ["<pad>", "<unk>"]
    
        
#     def train(self, text, vocab_size = None):
#         # Simple word-level tokenizer
#         words = text.split()
#         word_counts = {}
#         for word in words:
#             word_counts[word] = word_counts.get(word, 0) + 1
            
#         # Sort by frequency and take top vocab_size words
#         sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
#         # if len(sorted_words) > vocab_size:
#         #     sorted_words = sorted_words[:vocab_size]
            
#         # Build vocab
#         self.vocab = {word: idx for idx, (word, _) in enumerate(sorted_words)}
#         self.ids_to_tokens = [word for word, _ in sorted_words]
        
#         # Add special tokens
#         # self.vocab['<unk>'] = len(self.vocab)
#         # self.ids_to_tokens.append('<unk>')
#         # self.vocab['<pad>'] = len(self.vocab)
#         # self.ids_to_tokens.append('<pad>')
        
#     def encode(self, text):
#         words = text.split()
#         return [self.vocab.get(word, self.vocab['<unk>']) for word in words]
    
#     def decode(self, ids):
#         return ' '.join([self.ids_to_tokens[id] for id in ids])

from utils.tokenizer import SimpleTokenizer
tokenizer = SimpleTokenizer()

# my_text = "Hello Hello I I I am Vishal Chaurasiya"

# tokenizer.train(text=my_text)
# print(tokenizer.vocab)
# encodings = tokenizer.encode("Hello Vishal I am ")
# print(f"The encoding Sequence is {encodings}")
# decoding = tokenizer.decode(encodings)
# print(f"The decoding Sequence is {decoding}")

from utils.data_loader import TextDataset,get_data_loader
from utils.config import load_config,merge_configs
text = ""
# Read the file
with open("tiny_stories.txt", "r", encoding="utf-8") as f:
    content = f.readlines()

# Split stories by double newlines (paragraph separator)
print(content[3])
stories = []
for i,item in enumerate(content):
    # story = ""
    # if (i+1) % 6 == 0:
    #     if len(item) != 0:
    #         print(item,type(item))
    print(item,len(item),type(item))
    break
            
        
    
# tokenizer.train(data)
# encodings = tokenizer.encode(data)

# encodings = torch.tensor(encodings)

# # print(len(data))
# # print(len(encodings))

# base_config = load_config('configs/tiny_model.yaml')
# train_config = load_config('configs/tiny_train.yaml')
# config = merge_configs(base_config, train_config)

# # dataset = TextDataset(data=encodings,block_size=256)
# train_loader = get_data_loader(encodings,config)

# for x,y in train_loader:
#     print(f"Input (x) shape -> {x.shape}")
#     print(f"Output (y) shape -> {y.shape}")
#     break
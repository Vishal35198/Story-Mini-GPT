import torch
from torch.utils.data import Dataset, DataLoader


class TextDataset(Dataset):
    """
    Text Dataset Class to load the dataset into the data loader and distribute to chunks 
    Args:
        data(list, nd.array): Tokenized text in tensor or array format
        block_size(int) : The block size represent the seqeunce length of the chunk
        
    """
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size
        
    def __len__(self):
        # print(len(self.data) - self.block_size)
        return len(self.data) - self.block_size
        
    def __getitem__(self, idx):
        chunk = self.data[idx:idx + self.block_size + 1]
        x = chunk[:-1].clone().detach().long()
        y = chunk[1:].clone().detach().long()
        # y = chunk[1].clone().detach().long() for the next token (more efficent)

        return x, y

def get_data_loader(data, config):
    dataset = TextDataset(data, config['model']['block_size'])
    loader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
    )
    return loader

def read_from_file(path):
    """Read from the files """
    with open(path,'r') as file:
        d = file.read()

    return d
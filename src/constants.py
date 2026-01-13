import torch

# Parameters for model
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 1
MAX_TOKENS = 32
BATCH_SIZE = 64
EPOCHS = 20
LR = 2e-3
D_MODEL = 256
NHEAD = 8
NUM_LAYERS = 2
FFN_DIM = 256

# Special tokens 
SPECIALS=["<pad>","<bos>","<eos>","<unk>"]
PAD,BOS,EOS,UNK=0,1,2,3
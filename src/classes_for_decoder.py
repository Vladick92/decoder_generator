from constants import *
from tokenization_utils import *
import random
from torch.utils.data import Dataset,DataLoader
import math
import torch.nn as nn


# Class for working with text data, that also handles split tokenization
class TextDataset(Dataset):
    def __init__(self,texts,max_len=MAX_TOKENS):
        self.samples=[encode_tokens(sent,max_len) for sent in texts]

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, index):
        index=torch.tensor(self.samples[index],dtype=torch.long)
        x=index[:-1]
        y=index[1:]
        return x,y

# Adding positional encoder as one of layers of network. For providing information actual place of word, becuase self attention ignores distances
class PositionalEncoder(nn.Module):
    def __init__(self,d_model,max_len=2048):
        super().__init__()
        pe=torch.zeros(max_len,d_model)
        posistion=torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        div_term=torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(posistion*div_term)
        pe[:,1::2]=torch.cos(posistion*div_term)
        self.register_buffer("pe",pe.unsqueeze(0))

    def forward(self,input):
        return input+self.pe[:,:input.size(1),:]
    
# Class for decoder neural network with positional encoding
class TransformerDecoderGenerator(nn.Module):
    def __init__(self,vocab_size,d_model=D_MODEL,nhead=NHEAD,layers=NUM_LAYERS,ffn=FFN_DIM):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,d_model,padding_idx=PAD)
        self.pos_enc=PositionalEncoder(d_model,MAX_TOKENS)
        dec_layer=nn.TransformerDecoderLayer(d_model,nhead,dim_feedforward=ffn,batch_first=True)
        self.decoder=nn.TransformerDecoder(dec_layer,num_layers=layers)
        self.projection=nn.Linear(d_model,vocab_size)

    @staticmethod
    def causal_mask(T,dev):
        return torch.triu(torch.ones(T,T,dtype=bool,device=dev),diagonal=1)
    
    def forward(self,input):
        h=self.pos_enc(self.embedding(input))
        T=h.size(1)
        mask=self.causal_mask(T,h.device)
        memory=torch.zeros((h.size(0),1,h.size(2)),device=h.device)
        output=self.decoder(h,memory,tgt_mask=mask)
        return self.projection(output)
    
# Defining variables of model, optimizer, loss function for future training
model=TransformerDecoderGenerator(VOCAB_SIZE).to(DEV)
optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-2)
loss_func=nn.CrossEntropyLoss(ignore_index=PAD)

# Function for splitting whole corpus into train and test parts
def split_corpus():
    random.shuffle(CORPUS)
    split=int(0.9*len(CORPUS))
    train_text=TextDataset(CORPUS[:split],MAX_TOKENS)
    test_text=TextDataset(CORPUS[split:],MAX_TOKENS)
    train_corp=DataLoader(train_text,batch_size=BATCH_SIZE,shuffle=True,drop_last=True)
    test_corp=DataLoader(test_text,batch_size=BATCH_SIZE,shuffle=False,drop_last=False)
    return train_corp,test_corp
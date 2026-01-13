from constants import *
import pandas as pd

# Removing spaces, whitespaces, and moving to lower registers
def normilize_text(text:str):
    return ' '.join(text.lower().strip().split())

# Building vocabulary with simply counting through words
def build_vocab(texts,min_freq=1):
    from collections import Counter
    counter=Counter()
    for sent in texts:
        for word in normilize_text(sent).split():
            counter[word]+=1
    itos=SPECIALS[:]+sorted([word for word,f in counter.items() if f>=min_freq])
    stoi={word: i for i,word in enumerate(itos)}
    return stoi,itos

# Adding to tokens special tokens, like beginning of sentence, end, padding for getting max lenght, also for unknown words
def encode_tokens(text,max_len=MAX_TOKENS):
    toks=[BOS]+[stoi.get(word,UNK) for word in normilize_text(text).split()]+[EOS]
    toks=toks[:max_len]+[PAD]*max(0,max_len-len(toks))
    return toks

# Decoding tokens, and as same time ignoring special tokens
def decode_tokens(ids):
    words=[]
    for i in ids:
        if i in (PAD,BOS,EOS):
            continue
        words.append(itos[i])
    return " ".join(words)

# Reading all data for training
def make_corpus():
    corpus=[]
    for i in range(1,8):
        df=pd.read_csv(f'../datasets/Mistral7B_CME_v{i}.csv')
        df=df.iloc[:,1]
        corpus.extend(df.to_list())
    return corpus

# Defining text corpus and constant for neural network
CORPUS=make_corpus()
stoi,itos=build_vocab(CORPUS)
VOCAB_SIZE=len(itos)
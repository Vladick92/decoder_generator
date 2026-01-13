## **Business needs**

This model is designed for text generation task using a Transformer decoder architecture. The goal of the model is to generate next tokens based on previous context, learning language structure from given text corpus. It solves autoregressive language modeling problem, where model predicts next word step by step and can be used for text continuation. The model is implemented fully from scratch using PyTorch and includes custom tokenization, vocabulary building, positional encoding and decoder-only Transformer network. Training data is built from multiple CSV files combined into one text corpus.

## **Requirements**

* Python 3.13
* torch
* pandas
* transformers
* evaluate

## **Running**

### **Training model**

To start training decoder generator model execute:

```
python train.py
```

During training, text corpus is loaded from multiple CSV files and normalized (lowercase, removing extra spaces). Vocabulary is built manually by counting word frequencies, and special tokens such as BOS, EOS, PAD and UNK are added. Each text sample is encoded into fixed-length token sequence and shifted to create input–target pairs, where model learns to predict next token given previous ones.

Training is performed in autoregressive manner: input tokens are passed through embedding and positional encoding layers, then through Transformer decoder blocks with causal masking, so model cannot see future tokens. Loss is computed between predicted token distributions and true next tokens, and model parameters are updated using backpropagation.

The model architecture consists of:

* token embedding layer – converts token ids into dense vectors that represent semantic meaning of words
* positional encoding – adds information about position of tokens in sequence, which is required because self-attention does not encode order
* Transformer decoder blocks with causal masking – apply masked self-attention so model attends only to previous tokens and learns language dependencies
* linear projection to vocabulary size – maps decoder outputs to logits over full vocabulary for next-token prediction

Dataset is split into training and test parts using custom `split_corpus()` function.
Training process uses CrossEntropyLoss with padding ignored and AdamW optimizer. During training, gradient clipping is applied to stabilize learning and prevent exploding gradients.

Model quality is evaluated using:

* cross-entropy loss – measures how well predicted token probabilities match true tokens
* perplexity – shows how confident model is in its predictions
* BLEU score – evaluates similarity between generated text and reference continuation
* ROUGE-L score – measures overlap of longest common subsequence between generated and reference text

Metrics are printed every few epochs during training.

### **Getting predictions**

To generate text using trained decoder model, use generation function inside inference script, for example:

```
generate("your prompt text here")
```

The generation process starts from beginning-of-sentence token and autoregressively predicts next tokens until EOS token is reached or maximum length exceeded.
Model uses greedy decoding by selecting token with highest probability at each step.

Generated tokens are then decoded back into text, while special tokens are ignored.
This allows model to generate text continuations based on given prompt, using same tokenization and vocabulary as during training.

## **Metrics during training**

    epoch 5 | train CE/tok=1.1673 PPL=3.21 | val CE/tok=1.0719 PPL=2.92 BLEU=0.9590 ROUGE-L=0.9761
    epoch 10 | train CE/tok=0.8188 PPL=2.27 | val CE/tok=0.7644 PPL=2.15 BLEU=0.9633 ROUGE-L=0.9802
    epoch 15 | train CE/tok=0.6920 PPL=2.00 | val CE/tok=0.6483 PPL=1.91 BLEU=0.9643 ROUGE-L=0.9811
    epoch 20 | train CE/tok=0.6227 PPL=1.86 | val CE/tok=0.5954 PPL=1.81 BLEU=0.9646 ROUGE-L=0.9811


### [**Link for dataset**](https://www.kaggle.com/datasets/carlmcbrideellis/llm-mistral-7b-instruct-texts)
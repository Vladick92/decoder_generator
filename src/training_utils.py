import torch
from tokenization_utils import *
from classes_for_decoder import *
import evaluate

# Function for using model 
@torch.no_grad()
def generate(prompt,max_len_tokens=30):
    model.eval()
    init=[BOS]+[stoi.get(word,UNK) for word in normilize_text(prompt).split()]
    init=init[:MAX_TOKENS-2]
    x=torch.tensor(init,dtype=torch.long,device=DEV).unsqueeze(0)
    for _ in range(max_len_tokens):
        if x.size(1)>=MAX_TOKENS-1:
            break
        logits=model(x)
        next_id=logits[0,-1].argmax()
        x=torch.cat([x,next_id.view(1,1)],dim=1)
        if next_id.item()==EOS:
            break
    return decode_tokens(x[0].tolist())

# One epoch of training 
def run_epoch(dataloader,model,train):
    model.train(train)
    total_loss,total_tokens=0.0,0
    for x,y in dataloader:
        x,y=x.to(DEV),y.to(DEV)
        if train:
            optimizer.zero_grad()
        logits=model(x)
        loss=loss_func(logits.reshape(-1,logits.size(-1)),y.reshape(-1))
        if train:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step()
        total_loss+=loss.item()*x.numel()
        total_tokens+=x.numel()
    ce=total_loss/max(1,total_tokens)
    ppl=math.exp(ce)
    return ce,ppl

bleu_metric=evaluate.load('bleu')
rouge_metric=evaluate.load('rouge')

# Calculating BLEU metric 
def compute_bleu(pred_texts,ref_texts):
    if not pred_texts or not ref_texts or len(pred_texts)!=len(ref_texts):
        return 0.0
    filtered_preds,filtered_refs=[],[]

    for pred,ref in zip(pred_texts,ref_texts):
        if pred.strip() and ref.strip():
            filtered_preds.append(pred.strip())
            filtered_refs.append([ref.strip()])
    if not filtered_preds:
        return 0.0
    result=bleu_metric.compute(predictions=filtered_preds,references=filtered_refs)
    return float(result['bleu'])
    
# Calculating ROUGE-L metric 
def compute_rouge(pred_texts,ref_texts):
    if not pred_texts or not ref_texts:
        return 0.0
    preds=[str(p) for p in pred_texts]
    refs=[str(r) for r in ref_texts]
    result=rouge_metric.compute(predictions=preds,references=refs)
    return float(result['rougeL'])

# Function that loops over data and calculates all importer metrics
@torch.no_grad()
def evaluate_with_text_metrics(dataloader,model):
    model.eval()
    total_loss,total_tokens=0.0,0
    pred_texts,ref_texts=[],[]

    for x,y in dataloader:
        x,y=x.to(DEV),y.to(DEV)
        logits=model(x)
        loss=loss_func(logits.reshape(-1,logits.size(-1)),y.reshape(-1))
        total_loss+=loss.item()*x.numel()
        total_tokens+=x.numel()

        for i in range(x.size(0)):

            xtok=x[i].tolist()
            if EOS in xtok:
                xtok=xtok[:xtok.index(EOS)]
            elif PAD in xtok:
                xtok=xtok[:xtok.index(PAD)]
            prompt_str=decode_tokens(xtok)

            ytok=y[i].tolist()
            if EOS in ytok:
                ytok=ytok[:ytok.index(EOS)]
            elif PAD in ytok:
                ytok=ytok[:ytok.index(PAD)]
            reference_str=decode_tokens(ytok)
            if not reference_str.strip():
                continue

            gen_str=generate(prompt_str,max_len_tokens=max(1,len(ytok)))

            gen_words=gen_str.split()
            prompt_words=prompt_str.split()
            if len(gen_words)>len(prompt_words):
                gen_cont=" ".join(gen_words[len(prompt_words):])
            else:
                gen_cont=gen_str

            pred_texts.append(gen_cont.strip())
            ref_texts.append(reference_str.strip())

    ce=total_loss/max(1,total_tokens)
    ppl=math.exp(ce)
    bleu=compute_bleu(pred_texts,ref_texts) if pred_texts and ref_texts else 0.0
    rouge=compute_rouge(pred_texts,ref_texts) if pred_texts and ref_texts else 0.0
    return ce,ppl,bleu,rouge

# Main function for training, using constants from constants.py
def train_decoder(model):
    train_corp,test_corp=split_corpus()
    for epoch in range(1,EPOCHS+1):
        tr_ce,tr_ppl=run_epoch(train_corp,model,train=True)
        va_ce,va_ppl,va_bl,va_ro=evaluate_with_text_metrics(test_corp,model)
        if epoch%5==0:
            print(f"train CE/tok={tr_ce:.4f} PPL={tr_ppl:.2f} "
            f"| val CE/tok={va_ce:.4f} PPL={va_ppl:.2f} BLEU={va_bl:.4f} ROUGE-L={va_ro:.4f}")
"""RQ1 familiar-template sample efficiency. Run from the project root.
Local preflight: python src/run_rq1.py --check-data
GPU: python -u src/run_rq1.py --model vintage --budget 50 --output outputs/unique_run
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random
import time

from evaluator_v2 import evaluate_program

MODELS = {
    'vintage': ('xlr8harder/talkie-1930-13b-base-tf', '7cf020702ef7fd68ac16c85aaea389206ded519e'),
    'modern': ('xlr8harder/talkie-web-13b-base-tf', '963f2bba0c3fceacb69f57f671015ca3eb162808'),
}
TARGETS = ['attn_query', 'attn_key', 'attn_value', 'attn_resid', 'mlp_gate', 'mlp_linear', 'mlp_resid']
PREFIX = 'def solve(x):\n'
SEED, EPOCHS, ACCUM, LR = 42, 3, 3, 2e-4
MAX_NEW = 128
EXPECTED = {'train_50': 50, 'train_200': 200, 'train_500': 500, 'validation': 50, 'test_familiar': 150}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def load_data(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    splits = {}
    for name, n in EXPECTED.items():
        path = root / (name + '.jsonl')
        assert sha(path) == manifest['sha256'][name], f'hash mismatch: {path}'
        rows = read_jsonl(path)
        assert len(rows) == n and len({r['id'] for r in rows}) == n, name
        counts = Counter(r['family'] for r in rows)
        assert counts == {f:n//5 for f in ('arithmetic','comparison','conditional','loop','list')}, name
        assert all(r['program'].startswith(PREFIX) and r['tests'] for r in rows)
        splits[name] = rows
    assert splits['train_50'] == splits['train_200'][:50] == splits['train_500'][:50]
    assert splits['train_200'] == splits['train_500'][:200]
    full = splits['train_500'] + splits['validation'] + splits['test_familiar']
    for field in ('id','instruction','program'):
        assert len({r[field] for r in full}) == len(full), f'overlap in {field}'
    return splits, manifest


def prompt_for(row):
    return ('Complete the Python function below. Return the requested value. '
            'Do not print or include explanations.\n'
            f"Instruction: {row['instruction']}\nProgram:\n{PREFIX}")


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def training_example(tokenizer, row):
    prompt = prompt_for(row)
    body = row['program'][len(PREFIX):]
    p, c = encode(tokenizer, prompt), encode(tokenizer, body)
    assert p and c and tokenizer.eos_token_id is not None
    assert tokenizer.decode(p+c, clean_up_tokenization_spaces=False) == prompt+body, row['id']
    ids = p+c+[tokenizer.eos_token_id]
    labels = [-100]*len(p)+c+[tokenizer.eos_token_id]
    assert len(ids) <= 512, row['id']
    return ids, labels


def metrics(records):
    n = len(records)
    valid = sum(r['syntax_valid'] for r in records)
    supported = sum(r['supported'] for r in records)
    correct = sum(r['execution_correct'] for r in records)
    errors = Counter((r['error'] or 'correct').split(':',1)[0] for r in records)
    return {'n':n, 'syntax_valid':valid, 'supported':supported, 'execution_correct':correct,
            'syntax_rate':valid/n, 'supported_rate':supported/n, 'pass_at_1':correct/n,
            'correct_given_syntax':correct/valid if valid else None,
            'correct_given_supported':correct/supported if supported else None,
            'eos_rate':sum(r['ended_with_eos'] for r in records)/n,
            'errors':dict(errors)}


def evaluate(model, tokenizer, rows, path, torch):
    model.eval()
    records = []
    with path.open('w') as f, torch.inference_mode():
        for i, row in enumerate(rows, 1):
            ids = torch.tensor([encode(tokenizer, prompt_for(row))], device='cuda', dtype=torch.long)
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=MAX_NEW, do_sample=False, use_cache=True,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id)
            gen = output[0, ids.shape[1]:].tolist()
            raw = tokenizer.decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            # Evaluate full continuation: no indentation repair, oracle trimming, or retries.
            candidate = PREFIX + raw
            record = {'id':row['id'], 'family':row['family'], 'template':row['template'],
                      'instruction':row['instruction'], 'raw_completion':raw, 'candidate':candidate,
                      'generated_tokens':len(gen), 'ended_with_eos':bool(gen and gen[-1]==tokenizer.eos_token_id),
                      **evaluate_program(candidate,row['tests'])}
            records.append(record)
            f.write(json.dumps(record)+'\n'); f.flush()
            if i%10==0 or i==len(rows):
                print(f'Eval {i}/{len(rows)} correct={sum(r["execution_correct"] for r in records)}',flush=True)
    grouped = defaultdict(list)
    templates = defaultdict(list)
    for record in records:
        grouped[record['family']].append(record)
        templates[record['template']].append(record)
    return {'overall':metrics(records), 'by_family':{k:metrics(v) for k,v in sorted(grouped.items())},
            'by_template':{k:metrics(v) for k,v in sorted(templates.items())}}


def train_model(model, encoded, torch, out):
    params = [p for p in model.parameters() if p.requires_grad]
    assert params
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
    rng = random.Random(SEED)
    steps, losses = 0, []
    model.train()
    with (out/'training_loss.jsonl').open('w') as f:
        for epoch in range(EPOCHS):
            order = list(range(len(encoded))); rng.shuffle(order)
            for start in range(0,len(order),ACCUM):
                group = order[start:start+ACCUM]
                opt.zero_grad(set_to_none=True)
                values = []
                for j in group:
                    ids, labels = encoded[j]
                    x = torch.tensor([ids],device='cuda',dtype=torch.long)
                    y = torch.tensor([labels],device='cuda',dtype=torch.long)
                    loss = model(input_ids=x,attention_mask=torch.ones_like(x),labels=y,
                        use_cache=False,loss_chunk_size=64,return_logits=False).loss
                    v = loss.detach().item()
                    if not math.isfinite(v): raise RuntimeError(f'Non-finite loss {v}')
                    (loss/len(group)).backward()
                    values.append(v)
                norm = torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                opt.step(); opt.zero_grad(set_to_none=True); steps+=1
                mean = sum(values)/len(values); losses.append(mean)
                f.write(json.dumps({'epoch':epoch+1,'step':steps,'mean_example_loss':mean,
                                    'microbatches':len(group),'grad_norm':norm.item()})+'\n'); f.flush()
                if steps%10==0 or start+ACCUM>=len(order) or steps==1:
                    print(f'Epoch {epoch+1} step {steps} loss={mean:.6f}',flush=True)
    assert steps == EPOCHS*math.ceil(len(encoded)/ACCUM)
    return steps, losses


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/benchmark_v1'))
    p.add_argument('--check-data',action='store_true')
    p.add_argument('--model',choices=MODELS)
    p.add_argument('--budget',type=int,choices=[0,50,200,500])
    p.add_argument('--output',type=Path)
    p.add_argument('--split',choices=['validation','test_familiar'],default='test_familiar')
    a=p.parse_args()
    splits,manifest=load_data(a.data)
    if a.check_data:
        for name,rows in splits.items():
            print(name,len(rows),dict(sorted(Counter(r['family'] for r in rows).items())))
        full=splits['train_500']+splits['validation']+splits['test_familiar']
        assert all(evaluate_program(r['program'],r['tests'])['execution_correct'] for r in full)
        print('PASS: hashes, nested splits, disjoint tasks, family balance, all 700 references')
        return
    if a.model is None or a.budget is None or a.output is None:
        p.error('--model, --budget and --output are required for GPU runs')
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,BitsAndBytesConfig
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    if not torch.cuda.is_available(): raise RuntimeError('Use an allocated GPU node')
    random.seed(SEED); torch.manual_seed(SEED)
    start=time.monotonic()
    out=a.output; out.mkdir(parents=True,exist_ok=False)
    repo,rev=MODELS[a.model]
    train=splits[f'train_{a.budget}'] if a.budget else []
    test=splits[a.split]
    print(f'Model {a.model}, budget {a.budget}, split {a.split}, GPU {torch.cuda.get_device_name(0)}',flush=True)
    tok=AutoTokenizer.from_pretrained(repo,revision=rev,trust_remote_code=True,use_fast=False,local_files_only=True)
    encoded=[training_example(tok,r) for r in train]
    total=sum(len(ids) for ids,_ in encoded)
    supervised=sum(sum(t!=-100 for t in labels) for _,labels in encoded)
    conf=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(repo,revision=rev,trust_remote_code=True,
            use_safetensors=True,dtype=torch.bfloat16,quantization_config=conf,
            device_map={'':0},local_files_only=True)
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=0.05,
            target_modules=TARGETS,bias='none',task_type='CAUSAL_LM'))
    model.print_trainable_parameters()
    settings={'model':a.model,'repo':repo,'revision':rev,'budget':a.budget,'split':a.split,
        'precision':'NF4 double quantization, BF16 compute','seed':SEED,'epochs':EPOCHS if train else 0,
        'microbatch':1,'gradient_accumulation':ACCUM,'lr':LR,'lora_rank':16,'lora_alpha':32,
        'lora_dropout':0.05,'target_modules':TARGETS,'max_new_tokens':MAX_NEW,'decoding':'greedy',
        'prompt_example':prompt_for(test[0]),'extraction':'full generated continuation without repair',
        'training_tokens_per_epoch':total,'supervised_tokens_per_epoch':supervised,
        'manifest_sha256':sha(a.data/'manifest.json'),'test_sha256':manifest['sha256'][a.split],
        'train_sha256':manifest['sha256'].get(f'train_{a.budget}'),'gpu':torch.cuda.get_device_name(0),
        'script_sha256':sha(Path(__file__)),'evaluator_sha256':sha(Path(__file__).with_name('evaluator_v2.py'))}
    write_json(out/'settings.json',settings)
    steps,losses=0,[]
    if train:
        steps,losses=train_model(model,encoded,torch,out)
        model.save_pretrained(out/'adapter')
        results=evaluate(model,tok,test,out/'predictions.jsonl',torch)
    else:
        with model.disable_adapter():
            results=evaluate(model,tok,test,out/'predictions.jsonl',torch)
    summary={**settings,'optimizer_steps':steps,'mean_step_losses':losses,
             'elapsed_seconds':time.monotonic()-start,**results}
    write_json(out/'summary.json',summary)
    print(json.dumps(summary['overall'],indent=2),flush=True)


if __name__=='__main__': main()

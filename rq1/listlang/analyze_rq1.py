#!/usr/bin/env python3
"""Analyze corrected LISTLANG LEN RQ1 output. No GPU or model imports required.
Run from the LISTLANG repo: python scripts/analyze_rq1.py
Incomplete cells are not interpreted as zero accuracy. CSVs are always written;
matplotlib is optional. Only one completed run per model/budget/part is accepted.
"""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

MODELS = ('vintage', 'modern')
BUDGETS = (0, 50, 200, 500)
PARTS = ('test_id', 'test_ood')


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def wilson(k, n):
    if not n:
        return None, None
    z = 1.959963984540054
    p = k/n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return (0.0 if k == 0 else max(0, center-half)), (1.0 if k == n else min(1, center+half))


def metrics(pairs, mastery=None):
    n = len(pairs)
    parsed = sum(bool(r['parsed']) for _, r in pairs)
    correct = sum(bool(r['exec_pass']) for _, r in pairs)
    lo, hi = wilson(correct, n)
    mastered = [(i,r) for i,r in pairs if all(mastery.get(o['name'], False) for o in i['ops'])] if mastery is not None else []
    return dict(n=n, correct=correct, parsed=parsed, pass_at_1=correct/n if n else None,
                ci_low=lo, ci_high=hi, syntax_valid=parsed/n if n else None,
                semantics_given_syntax=correct/parsed if parsed else None,
                n_atoms_mastered=len(mastered) if mastery is not None else None,
                comp_gap=1-sum(bool(r['exec_pass']) for _,r in mastered)/len(mastered) if mastered else None,
                errors=dict(Counter(r['error'] for _,r in pairs if r.get('error'))))


def pair_rows(items, gens):
    if [i['item_id'] for i in items] != [r['item_id'] for r in gens]:
        raise ValueError('Prediction IDs/order do not match the expected dataset')
    if len({i['item_id'] for i in items}) != len(items):
        raise ValueError('Duplicate IDs within evaluation part')
    for r in gens:
        if not isinstance(r['parsed'], bool) or not isinstance(r['exec_pass'], bool):
            raise ValueError('Expected boolean parsed and exec_pass')
        if r['exec_pass'] and not r['parsed']:
            raise ValueError('Execution success without parse success')
    return list(zip(items, gens))


def load_cell(path, model, budget, part, data):
    summary = json.loads(path.read_text())
    cfg = summary['config']
    expected = dict(part=part, dialect='pythonic', shots=0, sft_format=True, seed=0, temperature=0.0, max_new_tokens=96,
                    limit=150 if part=='test_id' else 300, no_atoms=part=='test_id')
    for k,v in expected.items():
        if cfg.get(k) != v:
            raise ValueError(f'Unexpected config {k}: {cfg.get(k)!r} != {v!r}')
    if Path(cfg['suite']).name != 'len_s0':
        raise ValueError('Expected LEN suite')
    if bool(cfg.get('adapter')) != bool(budget):
        raise ValueError('Adapter presence inconsistent with budget')
    items = data[part][:cfg['limit']]
    atoms = [] if cfg['no_atoms'] else data['atoms_eval'][:cfg['atoms_limit']]
    if not cfg['no_atoms'] and cfg['atoms_limit'] != 100:
        raise ValueError('Expected 100 atom items')
    gens = read_jsonl(path.parent/'generations.jsonl')
    if len(gens) != len(items)+len(atoms):
        raise ValueError('Incomplete or unexpected prediction count')
    pairs = pair_rows(items, gens[:len(items)])
    atom_pairs = pair_rows(atoms, gens[len(items):])
    mastery = None if not atoms else {}
    for i,r in atom_pairs:
        op=i['ops'][0]['name']
        mastery[op]=mastery.get(op, False) or r['exec_pass']
    all_stats = metrics(pairs, mastery)
    for k, v in [('n', all_stats['n']), ('exec_pass', all_stats['pass_at_1']), ('syntax_valid', all_stats['syntax_valid'])]:
        if not math.isclose(summary['part'][k], v, abs_tol=1e-10):
            raise ValueError(f'Summary disagrees with raw predictions: {k}')
    missing = sum('has_shorter_equiv' not in i for i,_ in pairs)
    # Do not silently assume missing metadata is false.
    headline = None if missing else [(i,r) for i,r in pairs if not i['has_shorter_equiv']]
    subsets = {'all': pairs}
    if headline is not None:
        subsets['headline'] = headline
        subsets['shorter_equiv'] = [(i,r) for i,r in pairs if i['has_shorter_equiv']]
    results = []
    for subset, ps in subsets.items():
        row=dict(model=model,budget=budget,part=part,subset=subset,missing_flag=missing,
                 source=str(path),atom_accuracy=(sum(r['exec_pass'] for _,r in atom_pairs)/len(atom_pairs) if atom_pairs else None), **metrics(ps, mastery))
        results.append(row)
    return results, subsets


def write_csv(path, rows, cols):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore')
        w.writeheader()
        for row in rows:
            w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,dict) else v for k,v in row.items()})


def paired(a,b):
    a={i['item_id']:r['exec_pass'] for i,r in a}
    b={i['item_id']:r['exec_pass'] for i,r in b}
    if a.keys()!=b.keys():
        raise ValueError('Paired test IDs differ')
    n=len(a)
    vo=sum(a[k] and not b[k] for k in a)
    mo=sum(b[k] and not a[k] for k in a)
    d=vo+mo
    p=min(1.,2*sum(math.comb(d,i) for i in range(min(vo,mo)+1))/2**d) if d else 1.
    return dict(n=n,vintage_only=vo,modern_only=mo,modern_minus_vintage=(mo-vo)/n if n else None, mcnemar_exact_p=p if n else None)


def plot(rows,out):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib unavailable; CSVs saved. Run on Mac with matplotlib for plots.')
        return
    for subset in ('headline','all'):
        selection=[r for r in rows if r['subset']==subset and r['n']]
        if not selection: continue
        fig,ax=plt.subplots(figsize=(7,4.5))
        for model in MODELS:
            for part in PARTS:
                by={r['budget']:r for r in selection if r['model']==model and r['part']==part}
                if not by: continue
                y=[by[n]['pass_at_1'] if n in by else float('nan') for n in BUDGETS]
                c='C0' if model=='vintage' else 'C1'
                line=ax.plot(BUDGETS,y,marker='o',linestyle='-' if part=='test_id' else '--',color=c,label=f'{model} {part[5:].upper()}')[0]
                for n,r in by.items():
                    ax.errorbar(n,r['pass_at_1'],yerr=[[max(0,r['pass_at_1']-r['ci_low'])],[max(0,r['ci_high']-r['pass_at_1'])]],fmt='none',color=line.get_color(),capsize=3)
        ax.set(xlabel='Unique supervised examples',ylabel='Execution accuracy (pass@1)',ylim=(-.03,1.03),xticks=BUDGETS,title=f'LISTLANG LEN — {subset} items, seed 0')
        ax.legend(frameon=False); ax.grid(axis='y',alpha=.2); fig.tight_layout()
        fig.savefig(out/f'learning_curves_{subset}.png',dpi=250)
        plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/len_s0'))
    p.add_argument('--outputs',type=Path,default=Path('outputs'))
    p.add_argument('--out',type=Path,default=Path('analysis/rq1_len'))
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        i={'item_id':'a','ops':[{'name':'x'}]}; r={'item_id':'a','parsed':True,'exec_pass':True,'error':None}
        assert metrics([(i,r)],{'x':True})['comp_gap']==0
        assert metrics([])['semantics_given_syntax'] is None
        assert wilson(0,5)[0]==0 and math.isclose(wilson(5,5)[1],1)
        assert paired([(i,r)],[(i,{**r,'exec_pass':False})])['modern_minus_vintage']==-1
        assert pair_rows([i],[r])==[(i,r)]
        print('PASS: metrics, Wilson intervals, paired comparison and ID checks'); return
    data={part:read_jsonl(args.data/f'{part}.jsonl') for part in (*PARTS,'atoms_eval')}
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]; pairs={}; seen=set(); issues=[]
    for model in MODELS:
        for budget in BUDGETS:
            for part in PARTS:
                paths=sorted(args.outputs.glob(f'len_*/{model}/b{budget}/{part}/summary.json'))
                cell=(model,budget,part)
                if not paths: continue
                if len(paths)>1:
                    issues.append(f'{cell}: multiple completed paths; choose a single run before analysis: {paths}'); continue
                try:
                    rr, ss=load_cell(paths[0],*cell,data)
                except (ValueError,KeyError,OSError,TypeError) as e:
                    issues.append(f'{cell}: {e}'); continue
                rows.extend(rr); seen.add(cell)
                for subset, ps in ss.items(): pairs[(*cell,subset)]=ps
                if rr[0]['missing_flag']:
                    issues.append(f'{cell}: missing has_shorter_equiv metadata on {rr[0]["missing_flag"]} items; headline withheld')
    fields=['model','budget','part','subset','n','correct','parsed','pass_at_1','ci_low','ci_high','syntax_valid','semantics_given_syntax','atom_accuracy','n_atoms_mastered','comp_gap','errors','missing_flag','source']
    write_csv(args.out/'metrics.csv',rows,fields)
    ix={(r['model'],r['budget'],r['part'],r['subset']):r for r in rows}
    ratios=[]; comparisons=[]
    for budget in BUDGETS:
        for subset in ('headline','all'):
            for model in MODELS:
                idr=ix.get((model,budget,'test_id',subset),{}).get('pass_at_1')
                odr=ix.get((model,budget,'test_ood',subset),{}).get('pass_at_1')
                if idr is not None and odr is not None:
                    ratios.append(dict(model=model,budget=budget,subset=subset,id_accuracy=idr,ood_accuracy=odr,ood_id_ratio=odr/idr if idr else None))
            for part in PARTS:
                a=pairs.get(('vintage',budget,part,subset)); b=pairs.get(('modern',budget,part,subset))
                if a is not None and b is not None:
                    comparisons.append(dict(budget=budget,part=part,subset=subset,**paired(a,b)))
    write_csv(args.out/'ratios.csv',ratios,['model','budget','subset','id_accuracy','ood_accuracy','ood_id_ratio'])
    write_csv(args.out/'paired.csv',comparisons,['budget','part','subset','n','vintage_only','modern_only','modern_minus_vintage','mcnemar_exact_p'])
    status=[dict(model=m,budget=b,part=p,status='complete' if (m,b,p) in seen else 'missing_or_invalid') for m in MODELS for b in BUDGETS for p in PARTS]
    write_csv(args.out/'status.csv',status,['model','budget','part','status'])
    (args.out/'issues.txt').write_text('\n'.join(issues)+'\n' if issues else 'No issues detected.\n')
    print(f'Completed evaluation cells: {len(seen)}/16 (includes budget 500)')
    for s in status:
        print(f"{s['model']:7} {s['budget']:3} {s['part']:8} {s['status']}")
    for issue in issues: print('WARNING:',issue)
    if rows: plot(rows,args.out)
    print('Analysis saved to',args.out)


if __name__=='__main__': main()

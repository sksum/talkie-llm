#!/usr/bin/env python3
"""Run the existing LISTLANG analyzer separately for each training seed.
Run from the repo root: python scripts/analyze_rq1_seeds.py
No GPU required. Incomplete runs remain missing, never zero.
"""
import argparse
import csv
import json
import statistics as stats
import sys
from pathlib import Path

MODELS = ('vintage', 'modern')
BUDGETS = (0, 50, 200, 500)
PARTS = ('test_id', 'test_ood')

def expected(budget):
    return (0, 1, 2) if budget in (50, 200) else (0,)

def write_csv(path, rows, fields):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)

def verify(row, seed):
    p = Path(row['source'])
    budget = int(row['budget'])
    cfg = json.loads((p.parent.parent/'rq1_config.json').read_text())
    manifest = json.loads((p.parent.parent.parent/'training_manifest.json').read_text())
    if cfg['seed'] != seed or cfg['budget'] != budget or manifest['seed'] != seed:
        raise ValueError(f'Training seed or budget mismatch: {p}')
    if cfg.get('evaluation_seed', 0) != 0:
        raise ValueError(f'Evaluation seed mismatch: {p}')
    if budget:
        b = manifest['budgets'][str(budget)]
        if b['n_items'] != budget or len(set(b['item_ids'])) != budget:
            raise ValueError(f'Training subset size mismatch: {p}')
        return manifest['train_sha256'], tuple(b['item_ids'])
    return manifest['train_sha256'], ()

def summarize(cells):
    rows=[]; gaps=[]
    for budget in BUDGETS:
        seeds=expected(budget)
        for part in PARTS:
            for model in MODELS:
                values=[(s,cells[s,model,budget,part]) for s in seeds if (s,model,budget,part) in cells]
                v=[float(r['pass_at_1']) for _,r in values]
                rows.append(dict(model=model,budget=budget,part=part,n_seeds=len(v),expected_seeds=len(seeds),
                    seeds=';'.join(str(s) for s,_ in values),mean_pass_at_1=stats.mean(v) if v else None,
                    sd_pass_at_1=stats.stdev(v) if len(v)>1 else None,
                    complete=len(v)==len(seeds)))
            values=[(s,float(cells[s,'modern',budget,part]['pass_at_1'])-float(cells[s,'vintage',budget,part]['pass_at_1']))
                    for s in seeds if (s,'modern',budget,part) in cells and (s,'vintage',budget,part) in cells]
            v=[x for _,x in values]
            gaps.append(dict(budget=budget,part=part,n_paired_seeds=len(v),expected_seeds=len(seeds),
                seeds=';'.join(str(s) for s,_ in values),mean_modern_minus_vintage=stats.mean(v) if v else None,
                sd_modern_minus_vintage=stats.stdev(v) if len(v)>1 else None,
                modern_wins=sum(x>0 for x in v),ties=sum(x==0 for x in v),vintage_wins=sum(x<0 for x in v),
                complete=len(v)==len(seeds)))
    return rows,gaps

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=Path('analysis/rq1_multiseed'))
    ap.add_argument('--self-test',action='store_true')
    args=ap.parse_args()
    if args.self_test:
        cells={(s,m,50,'test_id'):{'pass_at_1':v} for s,m,v in [(0,'vintage',.5),(0,'modern',.7),(1,'vintage',.7),(1,'modern',.9)]}
        rows,gaps=summarize(cells)
        r=next(r for r in rows if r['model']=='vintage' and r['budget']==50 and r['part']=='test_id')
        assert abs(r['mean_pass_at_1']-.6)<1e-10 and r['n_seeds']==2 and not r['complete']
        assert abs(r['sd_pass_at_1']-.1414213562373095)<1e-10
        g=next(r for r in gaps if r['budget']==50 and r['part']=='test_id')
        assert abs(g['mean_modern_minus_vintage']-.2)<1e-10 and g['modern_wins']==2
        assert rows[0]['mean_pass_at_1'] is None and rows[0]['sd_pass_at_1'] is None
        print('PASS: seed means, sample SD, missing cells and matched-seed differences'); return
    args.out.mkdir(parents=True,exist_ok=True)
    cells={}; signatures={}; issues=[]; per_seed=[]
    import analyze_rq1 as analyzer
    # The original plot function labels every plot seed 0. Do not emit misleading repeat plots.
    analyzer.plot = lambda rows, out: None
    for seed in (0,1,2):
        root=Path('outputs') if seed==0 else Path('outputs/seed_repeats')/f's{seed}'
        out=args.out/f's{seed}'
        argv=sys.argv
        try:
            sys.argv=['analyze_rq1.py','--outputs',str(root),'--out',str(out)]
            analyzer.main()
        finally:
            sys.argv=argv
        text=(out/'issues.txt').read_text().strip()
        if text!='No issues detected.': issues.append(f'Seed {seed}: {text}')
        with (out/'metrics.csv').open(newline='') as f:
            for r in csv.DictReader(f):
                if r['subset']!='headline': continue
                model,budget,part=r['model'],int(r['budget']),r['part']
                if seed not in expected(budget):
                    issues.append(f'Unexpected seed/budget: {seed}/{budget}'); continue
                key=(seed,model,budget,part)
                try: sig=verify(r,seed)
                except (ValueError, KeyError, OSError, TypeError) as e:
                    issues.append(str(e)); continue
                signatures[key]=sig; cells[key]=r
    # Do not compare runs with different selected training examples.
    for seed in (0,1,2):
        for budget in BUDGETS:
            for part in PARTS:
                a=(seed,'vintage',budget,part); b=(seed,'modern',budget,part)
                if a in signatures and b in signatures and signatures[a]!=signatures[b]:
                    issues.append(f'Mismatched training subsets: seed {seed} budget {budget} {part}; both withheld')
                    cells.pop(a,None); cells.pop(b,None)
    for (seed,_,_,_),r in sorted(cells.items()): per_seed.append(dict(seed=seed,**r))
    fields=['seed','model','budget','part','subset','n','correct','parsed','pass_at_1','ci_low','ci_high','syntax_valid','semantics_given_syntax','atom_accuracy','n_atoms_mastered','comp_gap','errors','missing_flag','source']
    write_csv(args.out/'per_seed_headline.csv',per_seed,fields)
    rows,gaps=summarize(cells)
    write_csv(args.out/'seed_summary.csv',rows,list(rows[0]))
    write_csv(args.out/'seed_gaps.csv',gaps,list(gaps[0]))
    (args.out/'issues.txt').write_text('\n'.join(issues)+'\n' if issues else 'No issues detected.\n')
    print(f'Validated headline cells: {len(cells)}/32')
    for r in rows:
        v=r['mean_pass_at_1']; sd=r['sd_pass_at_1']
        print(f"{r['model']:7} {r['budget']:3} {r['part']:8} seeds={r['n_seeds']}/{r['expected_seeds']} mean={v:.2%}" if v is not None else f"{r['model']:7} {r['budget']:3} {r['part']:8} missing",f"SD={sd:.2%}" if sd is not None else 'SD=NA')
    for issue in issues: print('WARNING:',issue)
    print('Saved to',args.out)

if __name__=='__main__': main()

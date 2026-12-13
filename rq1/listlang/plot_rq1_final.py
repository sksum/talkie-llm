#!/usr/bin/env python3
"""Generate final LEN figures from validated per_seed_headline.csv. No GPU needed."""
import argparse, csv, math, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BUDGETS=(0,50,200,500)
MODELS=('vintage','modern')
PARTS=('test_id','test_ood')
STYLE={'vintage':('#B65C00','o','--','Vintage'), 'modern':('#1764A3','s','-','Modern')}
def expected(b): return (0,1,2) if b in (50,200) else (0,)
def load(path):
    cells={}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['subset']!='headline': continue
            key=(int(r['seed']),r['model'],int(r['budget']),r['part'])
            if key in cells: raise ValueError(f'Duplicate cell: {key}')
            n,c,p=map(int,(r['n'],r['correct'],r['parsed']))
            if n != {'test_id':145,'test_ood':296}[key[3]] or not 0<=c<=p<=n:
                raise ValueError(f'Invalid counts: {key}')
            if 'pass_at_1' in r and not math.isclose(float(r['pass_at_1']),c/n):
                raise ValueError(f'Accuracy mismatch: {key}')
            cells[key]={'acc':100*c/n,'syntax':100*p/n,'semantic':100*c/p if p else None}
    want={(s,m,b,t) for b in BUDGETS for s in expected(b) for m in MODELS for t in PARTS}
    if set(cells)!=want: raise ValueError(f'Missing {sorted(want-set(cells))}; extra {sorted(set(cells)-want)}')
    return cells

def summary(vals):
    vals=[v for v in vals if v is not None]
    return (st.mean(vals),st.stdev(vals) if len(vals)>1 else None,len(vals)) if vals else (None,None,0)
def plot_series(ax, data, color, marker, linestyle):
    points=[(b,summary(data[b])) for b in BUDGETS if any(v is not None for v in data[b])]
    ax.plot([b for b,_ in points],[x[0] for _,x in points],color=color,ls=linestyle,lw=1.65,zorder=2)
    for b,(mean,sd,n) in points:
        ax.errorbar(b,mean,yerr=sd,fmt=marker if n>1 else 'D',ms=5.2,color=color,
                    markerfacecolor=color if n>1 else 'white',markeredgewidth=1.3,
                    capsize=3,elinewidth=1.1,zorder=3)

def axis(ax,title,ylabel,lim=(-3,105),ticks=(0,25,50,75,100)):
    ax.set_title(title,loc='left',fontweight='bold',pad=8)
    ax.set_xlabel('Supervised training examples'); ax.set_ylabel(ylabel)
    ax.set_xticks(BUDGETS); ax.set_xlim(-22,522); ax.set_ylim(*lim); ax.set_yticks(ticks)
    ax.grid(axis='y',alpha=.23,lw=.6); ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)

def figure():
    fig,axs=plt.subplots(1,2,figsize=(7.15,3.25))
    fig.subplots_adjust(left=.09,right=.98,bottom=.23,top=.83,wspace=.35)
    return fig,axs

def finish(fig,out,name,models=True):
    if models:
        handles=[Line2D([],[],color=c,marker=mk,ls=ls,label=lab,ms=5) for c,mk,ls,lab in STYLE.values()]
        handles.append(Line2D([],[],color='#555555',marker='D',mfc='white',ls='none',label='Single run',ms=5))
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.995),ncol=3,frameon=False)
    fig.text(.5,.035,'50 and 200: mean ± sample SD (3 runs); 0 and 500: seed 0 only.',ha='center',fontsize=8)
    for ext in ('pdf','png'):
        fig.savefig(out/f'{name}.{ext}',dpi=350,facecolor='white')
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',type=Path,default=Path('analysis/rq1_multiseed/per_seed_headline.csv')); ap.add_argument('--out',type=Path,default=Path('analysis/rq1_multiseed/figures')); args=ap.parse_args()
    cells=load(args.input); out=args.out; out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'pdf.fonttype':42,'axes.linewidth':.7})
    def data(m,t,k): return {b:[cells[s,m,b,t][k] for s in expected(b)] for b in BUDGETS}
    rows=[]
    for b in BUDGETS:
        for t in PARTS:
            for m in MODELS:
                for metric in ('acc','syntax','semantic'):
                    v,sd,n=summary(data(m,t,metric)[b]); rows.append([m,b,t,metric,n,v,sd])
    with (out/'figure_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['model','budget','part','metric','n_seeds','mean_percent','sample_sd_pp']); w.writerows(rows)
    fig,axs=figure()
    for ax,t,title in zip(axs,PARTS,('(a) In-distribution','(b) Length generalization')):
        for m,(c,mk,ls,_) in STYLE.items(): plot_series(ax,data(m,t,'acc'),c,mk,ls)
        axis(ax,title,'Execution accuracy (%)')
    finish(fig,out,'rq1_learning_curves')
    fig,axs=figure()
    for ax,k,title,ylab in zip(axs,('syntax','semantic'),('(a) OOD syntax','(b) OOD conditional semantics'),('Valid programs (%)','Correct given valid syntax (%)')):
        for m,(c,mk,ls,_) in STYLE.items(): plot_series(ax,data(m,'test_ood',k),c,mk,ls)
        axis(ax,title,ylab)
    axs[1].text(.02,.04,'Undefined at budget 0',transform=axs[1].transAxes,fontsize=8,color='#555555')
    finish(fig,out,'rq1_syntax_semantics')
    fig,axs=figure()
    for t,c,mk,ls,label in [('test_id','#555555','o','--','ID'),('test_ood','#1764A3','s','-','OOD')]:
        gaps={b:[cells[s,'modern',b,t]['acc']-cells[s,'vintage',b,t]['acc'] for s in expected(b)] for b in BUDGETS}
        plot_series(axs[0],gaps,c,mk,ls)
        axs[0].plot([],[],color=c,marker=mk,ls=ls,label=label)
    axis(axs[0],'(a) Modern advantage','Modern − vintage (pp)',(-2,35),(0,10,20,30)); axs[0].legend(frameon=False,loc='upper right')
    for m,(c,mk,ls,lab) in STYLE.items():
        ratios={b:[100*cells[s,m,b,'test_ood']['acc']/cells[s,m,b,'test_id']['acc'] if cells[s,m,b,'test_id']['acc'] else None for s in expected(b)] for b in BUDGETS}
        plot_series(axs[1],ratios,c,mk,ls); axs[1].plot([],[],color=c,marker=mk,ls=ls,label=lab)
    axis(axs[1],'(b) OOD/ID ratio','OOD / ID accuracy (%)'); axs[1].legend(frameon=False,loc='lower right'); axs[1].text(.02,.04,'Undefined at budget 0',transform=axs[1].transAxes,fontsize=8,color='#555555')
    finish(fig,out,'rq1_generalization',models=False)
    print(f'PASS: {len(cells)} cells; figures and metrics saved to {out}')
if __name__=='__main__': main()

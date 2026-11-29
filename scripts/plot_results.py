"""[확실] Rebuild release plots from existing CSVs and archived result tables."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import reproduce
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'#f7f8fa','axes.facecolor':'#f7f8fa','svg.hashsalt':'connectome-release'})
OUT=ROOT/'figures';OUT.mkdir(exist_ok=True);INDEX=[];COL=['#285ec4','#087e8b','#bb6831']
def data(p):return json.loads((ROOT/'reference/results'/p).read_text())
def save(fig,name,title,caption,sources,level):
 fig.tight_layout();fig.savefig(OUT/(name+'.svg'),metadata={'Date':None});fig.savefig(OUT/(name+'.png'),dpi=150);plt.close(fig)
 INDEX.append({'id':name,'title':title,'caption':caption,'file':'figures/'+name+'.svg','png':'figures/'+name+'.png','sources':sources,'aggregation':level})
r=reproduce.d450();arms=reproduce.ARMS
fig,ax=plt.subplots(figsize=(8,4.5));vals=[r['per_arm'][a]['avoid_rate'] for a in arms];ci=np.array([r['per_arm'][a]['avoid_cp95'] for a in arms])
ax.bar(arms,np.array(vals)*100,color=COL,width=.55);ax.errorbar(arms,np.array(vals)*100,yerr=np.array([np.array(vals)-ci[:,0],ci[:,1]-np.array(vals)])*100,fmt='none',color='#142033',capsize=5)
for i,a in enumerate(arms):ax.text(i,vals[i]*100+5,f"{r['per_arm'][a]['avoid']}/256",ha='center')
ax.set(ylim=(0,105),ylabel='Avoidance (%)',title='D450 · Registered primary comparison did not detect a difference')
save(fig,'d450-avoid','D450 · Avoidance','G0 versus TTC: registered primary, p = 0.42616. G1sym: registered secondary. Exact per-arm CP 95% intervals; 256 paired trajectories in a fixed distribution.',['data/d450_episodes.csv','reference/results/f4/f4_d450_confirm.json'],'recomputed from episode rows')
fig,ax=plt.subplots(figsize=(8,4));ks=np.array([r['per_arm'][a]['avoid'] for a in arms]);ax.bar(arms,ks,label='Avoid',color='#087e8b');ax.bar(arms,256-ks,bottom=ks,label='Hit',color='#bb6831');ax.set(ylabel='Episodes',ylim=(0,280),title='All 256 ball episodes stay in each denominator');ax.legend()
save(fig,'d450-counts','Success and failure counts','No failures removed. Avoidance is absence of recorded ball contact, not a general safety claim.',['data/d450_episodes.csv'],'recomputed from episode rows')
fig,ax=plt.subplots(figsize=(8,4));labels=[]
for i,(label,v) in enumerate(r['comparisons'].items()):
 low,high=v['diff_ci95_conditional_exact'];ax.plot([low*100,high*100],[i,i],lw=3,color=COL[i]);ax.plot(v['diff_2_minus_1']*100,i,'o',color=COL[i]);labels.append(label.title()+': '+v['arms'][1]+' − '+v['arms'][0])
ax.axvline(0,color='#667');ax.set(yticks=range(3),yticklabels=labels,xlabel='Paired difference (percentage points)',title='D450 · Primary, secondary and exploratory contrasts')
save(fig,'d450-paired','D450 · Paired differences','Intervals are conditional on the observed discordant-pair count, not unconditional population risk-difference intervals. Cluster dependence remains.',['data/d450_episodes.csv'],'recomputed conditional CP intervals')
rows=reproduce.rows_for('d450');fig,ax=plt.subplots(figsize=(8,4))
for a,c in zip(arms,COL):
 v=[float(x['lead_s']) for x in rows if x['arm']==a and x['has_ball']=='1' and x['lead_s']!=''];ax.hist(v,bins=np.arange(-.1,.601,.04),histtype='step',linewidth=2,label=a+' (n='+str(len(v))+')',color=c)
ax.legend();ax.set(xlabel='Command lead before predicted arrival (s)',ylabel='Episodes',title='D450 · Alarm lead distributions')
save(fig,'d450-lead','Alarm lead distributions','Available recorded command lead values; missing lead values are not silently assigned zero. Timing was not independently randomised.',['data/d450_episodes.csv'],'recomputed histogram, descriptive')
rows2=reproduce.rows_for('d452');fig,ax=plt.subplots(figsize=(8,4))
for i,side in enumerate(['left','right']):
 ks=[sum(x['hit_record']=='0' for x in rows2 if x['arm']==a and x['side']==side) for a in arms];ax.bar(np.arange(3)+(i-.5)*.34,np.array(ks)/96*100,.32,label=side,color=['#285ec4','#bb6831'][i])
ax.set(xticks=range(3),xticklabels=arms,ylabel='Avoidance (%)',ylim=(0,105),title='D452 · Symmetric decoder reduces the observed side asymmetry');ax.legend()
save(fig,'d452-side','D452 · Left and right','96 mirrored pairs. Side, environment index and asymmetric pose remain confounded. No real robot tested.',['data/d452_episodes.csv'],'recomputed from episode rows')
r2=json.loads((ROOT/'validation/reproduction.json').read_text())['results']['d452'];fig,ax=plt.subplots(figsize=(8,3.7))
for i,h in enumerate(['H1','H2']):
 v=r2[h];lo,hi=v['t_ci95'];ax.plot([lo*100,hi*100],[i,i],color=COL[i],lw=3);ax.plot(v['delta_right_minus_left']*100,i,'o',color=COL[i])
ax.axvline(0,color='#667');ax.set(yticks=[0,1],yticklabels=['H1 · TTC − G0','H2 · G1sym − G0'],xlabel='Right-minus-left interaction (percentage points)',title='D452 · Registered detector × side interactions')
save(fig,'d452-interaction','D452 · Interactions','Mirror-pair t intervals shown. Registered studentized sign flips use 200,000 draws and Holm(2); block sensitivity has only six units.',['data/d452_episodes.csv','validation/reproduction.json'],'recomputed registered statistics')
d=data('p0/p0_5_factorial.json');fig,ax=plt.subplots(figsize=(8,4));keys=['gf_gf','gf_side','side_gf','side_side'];means=[d['arms'][k]['cell_mean_dodge']*100 for k in keys];ax.bar(range(4),means,color=['#285ec4','#285ec4','#bb6831','#bb6831']);ax.set(xticks=range(4),xticklabels=['GF / GF','GF / side','side / GF','side / side'],ylabel='Cell-mean avoidance (%)',xlabel='Alarm source / direction source',ylim=(0,45),title='D403 / P0.5 · The alarm-source axis bundles rule, threshold and timing')
save(fig,'factorial','Alarm / direction 2 × 2','Archived cell means, not pooled episode rates. Parent calibration retained in source swaps. This is not a pure alarm-onset intervention.',['reference/results/p0/p0_5_factorial.json'],'archived aggregate, not newly reaggregated')
fig,axes=plt.subplots(1,2,figsize=(12,6),sharex=True)
for ax,reading in zip(axes,['main','sec']):
 d=data('f3_v2/f3_d327_tables_'+reading+'.json');pairs=dict(d['pairs'])
 if reading=='main':pairs.update(data('f3_v2/f3_d376_tables.json')['pairs'])
 for i,(k,v) in enumerate(pairs.items()):
  lo,hi=v['cell_mean_ci95'];c='#285ec4' if 'shuffled' in k else '#bb6831';ax.plot([lo*100,hi*100],[i,i],color=c,lw=2);ax.plot(v['cell_mean']*100,i,'o',color=c)
 ax.axvline(0,color='#667');ax.set(yticks=range(len(pairs)),yticklabels=[k.replace('circuit_','').replace('_gf','') for k in pairs],xlabel='Intact − rewired (percentage points)',title='Primary readout: 5 hemisphere realisations' if reading=='main' else 'Secondary readout: 2 hemisphere realisations')
save(fig,'rewiring','Wiring contrasts and readout dependence','Archived cell-mean 95% intervals, not multiplicity-adjusted family verdicts. Wiring, input statistics and refitted decoders vary together. False-alarm/decoder quality qualifications remain in source files.',['reference/results/f3_v2/f3_d327_tables_main.json','reference/results/f3_v2/f3_d327_tables_sec.json','reference/results/f3_v2/f3_d376_tables.json'],'archived aggregates; no independent wiring effect')
media=json.loads((ROOT/'media/index.json').read_text());m=next(x for x in media if x['condition']=='circuit_gf' and x['outcome']=='hit');t=json.loads((ROOT/m['timeline']).read_text());steps=t['steps'];x=np.arange(len(steps))/t['fps'];fig,axes=plt.subplots(3,1,figsize=(9,6),sharex=True)
axes[0].plot(x,[s['score'] for s in steps],color=COL[0]);axes[0].set(ylabel='GF readout score',title='One recorded failure · neural readout → alarm → command')
for k,c in [('cell_left',COL[0]),('cell_right',COL[2])]:axes[1].plot(x,[s[k] for s in steps],label=k,color=c)
axes[1].set_ylabel('Recorded GF output');axes[1].legend();axes[2].step(x,[s['action'] for s in steps],label='Action');axes[2].step(x,[float(s['latched']) for s in steps],label='Alarm latch');axes[2].set(xlabel='Episode time (s)',ylabel='Recorded output');axes[2].legend()
save(fig,'recorded-signals','Recorded neural and command signals','First available GF hit recording in the media index. Example only; original 50 Hz timeline. Action is the recorded control variable, not an inferred force. Missing output keys are unavailable in other records. Here both GF channels are present.',[m['timeline'],m['result']],'existing recording timeline')
(OUT/'index.json').write_text(json.dumps(INDEX,indent=2)+'\n');print(json.dumps({'plots':len(INDEX),'formats':['svg','png']}))

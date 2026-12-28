"""Figures 1-4 of the article. Run in experiments/ with 119.dat of the MIT-BIH Arrhythmia Database in the same folder."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'pdf.fonttype':42,'font.family':'Liberation Sans','mathtext.fontset':'custom','mathtext.rm':'Liberation Sans','mathtext.it':'Liberation Sans:italic','font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
W=5.9
# --- figure 1
raw=np.fromfile('119.dat',dtype=np.uint8).reshape(-1,3).astype(int)
a=((raw[:,1]&15)<<8)+raw[:,0]; a[a>2047]-=4096
s0=360*60*5; x=a[s0:s0+3600].astype(float); x-=x.mean(); x/=np.abs(x).max()
fig,ax=plt.subplots(figsize=(W,3.0)); ax.set_xlim(0,118); ax.set_ylim(0,60); ax.axis('off'); fig.subplots_adjust(0,0,1,1)
BL,OR,GY='#1f4e79','#b85c1e','#444444'
def box(x0,y0,w,h,t,c): ax.add_patch(FancyBboxPatch((x0,y0),w,h,boxstyle='round,pad=0.2,rounding_size=1',lw=1.1,ec=c,fc='white')); ax.text(x0+w/2,y0+h/2,t,ha='center',va='center',fontsize=8,linespacing=1.2)
def arr(x0,x1,y,c=GY,t=None):
    ax.add_patch(FancyArrowPatch((x0,y),(x1,y),arrowstyle='-|>',mutation_scale=9,lw=1.1,color=c,shrinkA=0,shrinkB=0))
    if t: ax.text((x0+x1)/2,y+1.3,t,ha='center',va='bottom',fontsize=8,color=c,fontweight='bold')
for y,l,c in ((43,'(a) Reconstruction-oriented code',OR),(13,'(b) Task-oriented code (this study)',BL)):
    ax.plot(np.linspace(1,16,len(x)),y+3.6*x,color='k',lw=.5); ax.text(8.5,y-5,'10 s, 2 leads\n5000 bytes',ha='center',va='top',fontsize=8); ax.text(0.5,y+13.5,l,fontsize=9,fontweight='bold',color=c,va='center')
box(22,37.5,20,11,'Transform coder\nor autoencoder',OR); box(56,37.5,17,11,'Decoded\nwaveform',OR); box(82,37.5,17,11,'Diagnostic\nmodel',OR)
arr(17,21.6,43); arr(42.4,55.6,43,OR,'16–1024 B'); arr(73.4,81.6,43); arr(99.4,105,43); ax.text(111,43,'Class',ha='center',va='center',fontsize=8.5)
box(22,13.5,20,9,'Learned encoder',BL); box(22,2.5,20,9,'QRS detector:\nRR statistics',BL); box(82,7.5,17,11,'Receiver',BL)
ax.plot([17,19.5],[13,13],color=GY,lw=1.1); ax.plot([19.5,19.5],[7,18],color=GY,lw=1.1); arr(19.5,21.6,18); arr(19.5,21.6,7)
ax.text(51,19.6,'1–32 B',ha='center',fontsize=8,color=BL,fontweight='bold'); ax.text(51,3.2,'+ 10 B',ha='center',fontsize=8,color=BL,fontweight='bold')
ax.plot([42.4,59],[18,18],color=BL,lw=1.1); ax.plot([42.4,59],[7,7],color=BL,lw=1.1); ax.plot([59,59],[7,18],color=BL,lw=1.1); arr(59,81.6,13,BL,'one packet'); arr(99.4,105,13); ax.text(111,13,'Class',ha='center',va='center',fontsize=8.5)
ax.plot([0,118],[31.6,31.6],color='#bbbbbb',lw=.6,ls='--')
fig.savefig('figure1.pdf')
# --- figure 2
ev=['cv','svdb','incart','edb','ds2']; F={e:json.load(open(f'../results/context/final_{e}.json')) for e in ev}
lab=['Cross-validation\n153 patients','Supraventricular\nheld out, 78','INCART\nheld out, 32','European ST-T\n79, exploratory','DS2\n22']
codes=[('L4','Short context, 4 B','#9aa0a6','o','none'),('L32','Short context, 32 B','#5f6368','s','none'),('RR10','RR only, 10 B','#c8860a','D','full'),('Hn','Short context 4 B + RR, 14 B','#d55e00','^','full'),('T4','Long context, 4 B','#3a9bd9','o','full'),('T32','Long context, 32 B','#0072b2','s','full'),('THn','Long context 4 B + RR, 14 B','#1b3a6b','v','full')]
fig,ax=plt.subplots(figsize=(W,3.5))
for j,(c,n,col,mk,fl) in enumerate(codes):
    xx=np.arange(5)+(j-3)*.115; r=[F[e]['codes'][c] for e in ev]
    ax.errorbar(xx,[q['macro'] for q in r],yerr=[q['sd'] for q in r],fmt=mk,color=col,ms=4.8,lw=.8,capsize=1.5,mfc='white' if fl=='none' else col,label=n)
for k in range(1,5): ax.axvline(k-.5,color='#dddddd',lw=.6)
ax.set_xticks(range(5)); ax.set_xticklabels(lab,fontsize=8); ax.set_ylabel('Three-class AUROC'); ax.set_ylim(.62,1); ax.grid(axis='y',color='#eeeeee',lw=.6)
fig.legend(*ax.get_legend_handles_labels(),ncol=3,frameon=False,loc='upper center',fontsize=8,columnspacing=1,handletextpad=.3); fig.tight_layout(rect=(0,0,1,.85)); fig.savefig('figure2.pdf')
# --- figure 3
S=json.load(open('../results/paired_bootstrap_stats.json'))
K={'Cross-validation':'hyb14_cv_vs_','Supraventricular':'hyb14_svdb_vs_','INCART':'hyb14_incart_vs_','European ST-T':'confirm_edb_hyb14_vs_','DS2':'hyb14_ds2_vs_'}
sub=['153 patients','held out, 78','held out, 32','confirmatory, 79','22']
C=[('learned','Learned, 4 B','#9aa0a6','o'),('learned32','Learned, 32 B','#4a5058','s'),('rr','RR intervals, 22 B','#c8860a','D')]
fig,(a1,a2)=plt.subplots(1,2,figsize=(W,3.7),sharey=True,gridspec_kw={'width_ratios':[1,1.15]})
for i,(n,k) in enumerate(K.items()):
    y0=-i
    for j,(c,l,col,mk) in enumerate(C):
        r=S[k+c+'_macro']; yy=y0+.24-.16*j
        a1.plot(r['b'],yy,mk,color=col,ms=5,label=l if i==0 else None); a2.plot(r['ci95'],[yy]*2,color=col,lw=1.6); a2.plot(r['diff'],yy,mk,color=col,ms=4.6)
        print(n,c,round(r['a'],3),round(r['b'],3),round(r['diff'],3),[round(v,3) for v in r['ci95']])
    a1.plot(r['a'],y0-.24,'^',color='#0072b2',ms=6,label='Hybrid, 14 B' if i==0 else None)
    if i: [q.axhline(-i+.5,color='#dddddd',lw=.6) for q in (a1,a2)]
a1.set_yticks([-i for i in range(5)]); a1.set_yticklabels([f'{n}\n{s}' for n,s in zip(K,sub)],fontsize=8); a1.set_xlim(.65,.97); a1.set_xlabel('Three-class AUROC'); a2.axvline(0,color='k',lw=.8); a2.set_xlabel('Hybrid minus other code (95% CI)')
a1.set_title('(a)',loc='left',fontsize=9,fontweight='bold'); a2.set_title('(b)',loc='left',fontsize=9,fontweight='bold'); a2.tick_params(axis='y',length=0)
for q in (a1,a2): q.grid(axis='x',color='#eeeeee',lw=.6)
fig.legend(*a1.get_legend_handles_labels(),ncol=4,frameon=False,loc='upper center',fontsize=8,columnspacing=1,handletextpad=.2); fig.tight_layout(rect=(0,0,1,.94)); fig.savefig('figure3.pdf')
# --- figure 4 (values of supplementary tables)
fig,ax=plt.subplots(figsize=(4.9,3.5))
def eb(x,v,**k): ax.errorbar(x,[a for a,_ in v],yerr=[b for _,b in v],capsize=2,lw=1.1,ms=5,**k)
eb([1,2,4,8,16,32],[(.852,.033),(.872,.029),(.878,.019),(.850,.029),(.860,.027),(.859,.040)],fmt='o-',color=BL,label='Task-oriented code')
eb([4,8,16,32,64,128,256],[(.658,.040),(.733,.029),(.766,.027),(.795,.018),(.838,.018),(.843,.025),(.855,.035)],fmt='s-',color=OR,label='Wavelet coder, deployed classifier')
eb([4.25,8.5,17,68,272],[(.719,.005),(.758,.009),(.778,.009),(.824,.013),(.841,.032)],fmt='s--',color=OR,mfc='white',label='Wavelet coder, matched classifier')
ax.axhline(.859,color=GY,ls=':',lw=1,label='Classifier on uncompressed windows'); ax.plot(22,.718,'*',color='#7a3b96',ms=10,ls='none',label='RR intervals (22 B)')
ax.set_xscale('log',base=2); ax.set_xticks([1,2,4,8,16,32,64,128,256]); ax.set_xticklabels([1,2,4,8,16,32,64,128,256]); ax.set_xlabel('Bytes per 10-s window (uncompressed: 5000)'); ax.set_ylabel('Three-class AUROC on DS2'); ax.set_ylim(.6,.95)
ax.legend(frameon=False,fontsize=8,loc='lower right',bbox_to_anchor=(1.02,0)); fig.tight_layout(); fig.savefig('figure4.pdf')

"""Regenerate all figures from exported aggregate rows."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]
F=P/'figures'; F.mkdir(exist_ok=True)
def data(n):return pd.read_csv(P/'generated_data'/(n+'.csv'))
B='#155781'; G='#007C73'; O='#BD501D'; K='#162F43'; S='#647282'; L='#CCD7E0'
mpl.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.labelsize':9,'axes.titlesize':9.5,'axes.titleweight':'bold','axes.titlelocation':'left','axes.edgecolor':'#abbac4','text.color':K,'axes.labelcolor':K,'ytick.color':K,'xtick.color':K,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.linewidth':.7,'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':8.5,'lines.linewidth':1.35,'svg.fonttype':'path','svg.hashsalt':'laya'})
def fig(h=2.2,n=1,cols=1):return plt.subplots(n,cols,figsize=(3.54,h),squeeze=False)[0:2]
def grid(a,c='x'):
    a.set_axisbelow(True); a.grid(axis=c,color='#dce4e9',linewidth=.55); a.tick_params(pad=3)
def save(f,name):
    for ext in ['png','svg']:f.savefig(F/(name+'.'+ext),dpi=500,bbox_inches='tight',pad_inches=.035,facecolor='white',metadata={'Date':None} if ext=='svg' else {})
    plt.close(f)
def key(f,labels,styles,y=1,x=.5):
    h=[Line2D([0],[0],color=c,marker=m,ls=ls,lw=1.3,ms=4.5) for c,m,ls in styles]
    f.legend(h,labels,loc='lower center',ncol=len(h),bbox_to_anchor=(x,y),borderaxespad=0,handlelength=1.4,handletextpad=.33,columnspacing=1.0)
def dots(src,tasks,labels,keys,legend,title,lim,ticks,name,h=2.05,scale=1):
    f,aa=fig(h);a=aa[0,0];f.subplots_adjust(left=.30,right=.96,top=.87,bottom=.20)
    arr=src.loc[tasks,keys].to_numpy(float)*scale
    styles=[(B,'o','None'),(O,'s','None'),(G,'^','None')][:len(keys)]
    grid(a);yy=np.arange(len(labels))
    for i,line in enumerate(arr):a.plot([min(line),max(line)],[i,i],color='#9eacb7',lw=1.25,zorder=1)
    for i,(c,m,_) in enumerate(styles):a.scatter(arr[:,i],yy,c=c,marker=m,s=23,zorder=3,linewidth=.45,edgecolor='white')
    a.set(yticks=yy,yticklabels=labels,xlim=lim,xticks=ticks,ylim=(len(labels)-.52,-.53),xlabel=title)
    key(f,legend,styles,.89)
    save(f,name)
f,ax=fig(2.65,2);f.subplots_adjust(left=.28,right=.96,hspace=.82,top=.87,bottom=.15)
t=data('scale')
for a,ds,names,units,fac,xx in [(ax[0,0],['banking77','clinc150','goemotions','goemotions_human_disagreement'],['BANKING77','CLINC150','Neutrality','Split votes'],'Change in accuracy or macro F1 (pp)',100,[-2,0,2,4,6,8,10]),(ax[1,0],['helpsteer2_confirmation','helpsteer2_challenge','helpsteer3_feedback_hard'],['Same source','Shifted','Hard ratings'],'Change in mean absolute error',1,[-.1,-.05,0,.05,.1])]:
    grid(a);a.axvline(0,color=S,lw=.9)
    for i,(seed,c,m) in enumerate(zip(t.seed.unique(),[B,O,G],['o','s','^'])):
        z=t[t.seed==seed].set_index('task').loc[ds]
        a.errorbar(z.delta*fac,np.arange(len(ds))+(i-1)*.23,xerr=np.array([z.delta-z.low,z.high-z.delta])*fac,color=c,marker=m,ms=3.2,ls='none',lw=.8,capsize=1.3,capthick=.75)
    a.set(yticks=range(len(ds)),yticklabels=names,xticks=xx,ylim=(len(ds)-.52,-.52),xlabel=units)
    a.xaxis.labelpad=2
key(f,['Seed 17','Seed 18','Seed 19'],[(B,'o','-'),(O,'s','-'),(G,'^','-')],.9)
save(f,'01_scale')
dots(data('exposure').set_index('task'),['banking77','clinc150','goemotions','goemotions_human_disagreement'],['BANKING77','CLINC150','Neutrality','Split votes'],['full','matched','mixed'],['Full single','Matched single','Mixed'],'Accuracy or macro F1 (%)',(45,95),[50,60,70,80,90],'02_exposure',1.8,100)
dots(data('hard_comments').groupby('arm').mean(),['ordinary_hard','ordinary_soft','hard_mix_hard','hard_mix_soft'],['Ordinary, hard','Ordinary, soft','Mined, hard','Mined, soft'],['fixed','tuned'],['Cutoff 0.5','Fitted cutoff'],'Macro F1 on split votes (%)',(35,62),[35,40,45,50,55,60],'03_binary',1.7,100)
t=data('risk_curves')
f,ab=fig(2.08,1,2);f.subplots_adjust(left=.116,right=.96,wspace=.29,bottom=.20,top=.74)
for a,d,limit in zip(ab[0],['banking77','clinc150'],[20,10]):
    grid(a,'y')
    for arm,c,m,ls in [('Laya',B,'o','-'),('SVM',O,'s','--')]:
        z=t[(t.task==d)&(t.model==arm)]
        a.plot(z.target_pct,z.risk*100,color=c,marker=m,markevery=(1,2),ms=2.9,ls=ls,lw=1.2)
    a.set(xlim=(0,102),ylim=(-.4,limit),xticks=[0,25,50,75,100],yticks=np.linspace(0,limit,5 if limit==20 else 6))
    a.set_title(d.upper(),pad=3)
ab[0,0].set_ylabel('Error among selected (%)',labelpad=1)
f.text(.54,.014,'Share selected (%)',ha='center')
key(f,['Laya 50K','Linear SVM'],[(B,'o','-'),(O,'s','--')],.875)
save(f,'04_risk')
t=data('order')
f,ax=fig(1.8);a=ax[0,0];f.subplots_adjust(left=.20,right=.94,bottom=.24,top=.85)
grid(a)
for d,c,k in [('banking77',B,-.18),('clinc150',G,.18)]:
    y=np.arange(3)+k
    bars=a.barh(y,t[t.task==d].any_flip_rate*100,height=.31,color=c,hatch='///' if k>0 else None,edgecolor='white',lw=.25)
    a.bar_label(bars,fmt='%.1f',padding=2,fontsize=8)
a.set(yticks=[0,1,2],yticklabels=['Base','Mix6','Mix50'],ylim=(2.52,-.5),xticks=[0,10,20,30,40],xlim=(0,46),xlabel='Requests with a label change (%)')
a.legend(a.containers,['BANKING77','CLINC150'],ncol=2,loc='lower center',bbox_to_anchor=(.44,1),handlelength=1.6,borderaxespad=0)
save(f,'05_order')
z=data('paired_and_calibration')
dots(z[z.arm=='50k'].set_index('task'),['banking77','clinc150','goemotions','goemotions_disagreement','helpsteer2_confirmation','helpsteer2_challenge'],['BANKING77','CLINC150','Neutrality','Split votes','Same source','Shifted'],['native_ece_15','calibrated_ece_15'],['Native','After scaling'],'Expected calibration error (%)',(0,17),[0,4,8,12,16],'06_calibration',2.1,100)
z=data('votes')
dots(z[z.model=='50k'].set_index('task'),['goemotions','goemotions_disagreement','tied','friends','emotionpush'],['Majority set','Split votes','Ties','Friends','EmotionPush'],['native','majority_temperature','vote_temperature'],['Native','Majority fit','Vote fit'],'Cross-entropy against vote shares',(.45,.88),[.5,.6,.7,.8],'07_votes',2,1)
t=data('score_budget')
f,ab=fig(1.98,1,2);f.subplots_adjust(left=.156,right=.972,wspace=.4,bottom=.20,top=.74)
for a,d,title,yy in zip(ab[0],['prism','oasst1'],['PRISM','OpenAssistant'],[[1,1.03,1.06,1.09],[.76,.80,.84,.88]]):
    grid(a,'y')
    for arm,c,m,ls in [('base',O,'s','--'),('final_mixed',B,'o','-')]:
        z=t[(t.source==d)&(t.model==arm)]
        a.plot(range(5),z.mae,color=c,marker=m,ms=3.3,ls=ls,lw=1.25)
    a.set(xticks=range(5),xticklabels=['0','10','25','50','100'],yticks=yy,xlim=(-.1,4.22))
    a.set_title(title,pad=3)
ab[0,0].set_ylabel('Mean absolute error')
f.text(.54,.006,'Labeled prompts per source',ha='center')
key(f,['Base','Mix6'],[(O,'s','--'),(B,'o','-')],.875)
save(f,'08_budget')
t=data('routing_policies');t=t[t.study=='banking_guard/results']
f,ax=fig(2.4);a=ax[0,0];f.subplots_adjust(left=.30,right=.97,top=.87,bottom=.19);grid(a)
a.axvline(5,color=O,ls='--',lw=1)
yy=[0,1,2,3.5,4.5,5.5];lab=['Prior','Veto','Recovery']*2
for j,(_,r) in enumerate(t.iterrows()):
    c=B if r.upper<.05 else O
    a.plot([100*r.false_rate,100*r.upper],[yy[j]]*2,color=c,lw=1.5)
    a.plot(100*r.false_rate,yy[j],color=c,marker='o',ms=4.2)
    a.plot(100*r.upper,yy[j],color=c,marker='|',ms=7,mew=1.35)
    a.text(100*r.upper+.16,yy[j],f'{100*r.upper:.2f}',va='center',ha='left',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=.2))
a.set(yticks=yy,yticklabels=lab,xticks=[0,2,4,6,8,10],xlim=(-.15,10),ylim=(6.1,-1.36),xlabel='Out-of-scope false acceptance (%)')
for y,s in [(-.91,'MInDS-14'),(2.65,'MultiDoGO')]: a.text(-3.75,y,s,ha='left',va='center',weight='bold',fontsize=9)
key(f,['Estimate','95% upper limit','5% target'],[(K,'o','None'),(K,'|','None'),(O,'','--')],.885)
save(f,'09_bank')

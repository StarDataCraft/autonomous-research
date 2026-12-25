"""All figures, in English and Chinese. Usage: python3 visuals.py   (reads ../results, writes ../figures/{en,zh})"""
import json,os,numpy as np,pandas as pd,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
BL,OR,AQ='#257de0','#f47230','#00b894';INK,MUT,GR,PALE='#1a1a1a','#5c5c5c','#e6e6e6','#c4cad3'
plt.rcParams.update({'font.family':['Noto Sans CJK SC','DejaVu Sans'],'font.size':11,'axes.edgecolor':'#9c9c9c','axes.labelcolor':MUT,'xtick.color':MUT,'ytick.color':MUT,'text.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':True,'axes.titlelocation':'left','axes.titleweight':'bold','axes.titlesize':12,'savefig.dpi':170})
R='../results/';ml=pd.read_csv(R+'viz_mathlib.csv.gz');sm=pd.read_csv(R+'viz_setmm.csv.gz');co=pd.read_csv(R+'cohorts.csv.gz');mc=pd.read_csv(R+'e6_mathlib.csv.gz')
E1=json.load(open(R+'e1_e2.json'));E6=json.load(open(R+'e6.json'));CI=json.load(open(R+'ci_extra.json'));F3=json.load(open(R+'e3_e4.json'))
ZH=False
t=lambda en,zh:zh if ZH else en
def head(f,a,b,y=.985,x=.03): f.text(x,y,a,fontsize=16,fontweight='bold',va='top');f.text(x,y-.062*(6/f.get_figheight()),b,fontsize=10.5,color=MUT,va='top',linespacing=1.4)
def save(f,n): f.savefig(f'../figures/{"zh" if ZH else "en"}/{n}.png',facecolor='white');plt.close(f)
def box(ax,x,y,w,h,s,fc,ec,c=INK,fs=11,b=False): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.12',fc=fc,ec=ec,lw=1.4));ax.text(x+w/2,y+h/2,s,ha='center',va='center',fontsize=fs,color=c,fontweight='bold' if b else 'normal',linespacing=1.45)
def arr(ax,a,b,c=MUT,r=0): ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,lw=1.7,color=c,connectionstyle=f'arc3,rad={r}',shrinkA=2,shrinkB=2))
U=lambda n:np.where(n==0,.35,n)
def landscape():
    f,ax=plt.subplots(figsize=(11,7));f.subplots_adjust(top=.84,bottom=.1,left=.08,right=.97)
    head(f,t('The famous theorems are not the ones that get used','著名的定理，不是最常被使用的定理'),t('43,600 theorems in the Metamath library. Each dot is one theorem; higher means other proofs cite it more often.','Metamath 库中的 43,600 个定理。每个点是一个定理，位置越高，被其他证明引用得越多。'))
    r=np.random.default_rng(0);g=sm[sm.celebrated==0];c=sm[sm.celebrated==1]
    j=lambda n:U(n)*2**r.uniform(-.28,.28,len(n))
    ax.scatter(g.I0,j(g.n.values),s=4,color=PALE,alpha=.35,lw=0,rasterized=True)
    k=sm.n.quantile(.98);h=g[g.n>=k];ax.scatter(h.I0,h.n,s=9,color=BL,alpha=.65,lw=0);ax.scatter(c.I0,U(c.n.values),s=52,color=OR,ec='white',lw=1,zorder=4)
    ax.set_yscale('log');ax.set_ylim(.2,40000);ax.set_xlim(-25,125);ax.set_yticks([.35,1,10,100,1000,10000],['0','1','10','100','1,000','10,000']);ax.grid(axis='y',color=GR,lw=.7);ax.set_axisbelow(True)
    ax.set_xlabel(t('compression: how much longer the fully expanded proof is than the statement (log₂)','压缩度：完全展开后的证明比陈述长多少倍（log₂）'));ax.set_ylabel(t('times cited','被引用次数'))
    def lab(n,s,dx,dy,ha='left',col=INK):
        q=sm[sm.name==n].iloc[0];y=float(U(np.array(q.n)));ax.annotate(s,(q.I0,y),(q.I0+dx,y*dy),fontsize=10,ha=ha,va='center',color=col,arrowprops=dict(arrowstyle='-',color=MUT,lw=.8,shrinkB=3),zorder=6,bbox=dict(fc='white',ec='none',alpha=.85,pad=1.5))
    lab('syl',t('syl (chain two implications): 15,366','syl（连接两个蕴含式）：15,366 次'),8,1.55);lab('eqid',t('eqid (A = A): 11,708','eqid（A = A）：11,708 次'),7,.95);lab('nnind',t('Mathematical induction: 82','数学归纳法：82 次'),14,3.2)
    lab('pnt',t('Prime Number Theorem: 0','素数定理：0 次'),-1,4.6,'center');lab('fta',t('Fundamental Theorem\nof Algebra: 1','代数基本定理：1 次'),-4,17,'center');lab('sbth',t('Schröder–Bernstein: 44','施罗德–伯恩斯坦定理：44 次'),-6,.36,'center')
    ax.text(62,2300,t('Tools: the 2% most cited','工具：引用最多的 2%'),color=INK,fontsize=11.5,fontweight='bold');ax.scatter([60],[2550],s=60,color=BL)
    ax.text(62,1150,t('Destinations: 83 celebrated theorems, none of them in the top 2%','目的地：83 个著名定理，没有一个进入前 2%') if ZH else 'Destinations: 83 celebrated theorems,\nnone of them in the top 2%',color=INK,fontsize=11.5,fontweight='bold',va='center');ax.scatter([60],[1150 if ZH else 1500],s=60,color=OR)
    save(f,'01_landscape')
def shared():
    f=plt.figure(figsize=(11,7.6));head(f,t('Why the reported correlation looks strong','那个“强相关”是怎么来的'),t('Proof length sits on both sides, so the two scores rise together even when usage is random.','证明长度同时出现在两边。即使引用数是随机的，两个分数也会一起升高。'))
    ax=f.add_axes([.03,.6,.94,.26]);ax.set_xlim(0,11);ax.set_ylim(0,2.6);ax.axis('off')
    box(ax,.1,.55,1.75,1.3,t('Compression','压缩度'),'#f3f5f8','#9c9c9c',b=True);ax.text(2.1,1.2,'=',fontsize=18,va='center',ha='center')
    box(ax,2.35,1.3,1.9,.8,t('proof length','证明长度'),'#fde8dc',OR,b=True);ax.plot([2.35,4.25],[1.18,1.18],color=INK,lw=1.4);box(ax,2.35,.25,1.9,.8,t('statement length','陈述长度'),'white','#9c9c9c')
    box(ax,5.2,.55,1.4,1.3,t('Utility','效用'),'#f3f5f8','#9c9c9c',b=True);ax.text(6.85,1.2,'=',fontsize=18,va='center',ha='center');box(ax,7.1,.8,1.4,.8,t('citations','引用数'),'#e0edfb',BL,b=True);ax.text(8.75,1.2,'×',fontsize=18,va='center',ha='center');box(ax,9,.8,1.9,.8,t('proof length','证明长度'),'#fde8dc',OR,b=True)
    ax.add_patch(FancyArrowPatch((3.3,2.12),(9.95,1.62),arrowstyle='<|-|>',mutation_scale=14,lw=1.8,color=OR,connectionstyle='arc3,rad=-.14'));ax.text(5.6,2.42,t('the same quantity','同一个量'),fontsize=10.5,ha='center',bbox=dict(fc='white',ec='none',pad=2))
    r=np.random.default_rng(0);n=ml.n.values;x=np.log2(ml.P/ml.S).values
    for i,(nn,ti,c) in enumerate(((n,t('Real data (Mathlib)','真实数据（Mathlib）'),BL),(r.permutation(n),t('Citation counts shuffled at random','引用数随机打乱之后'),AQ))):
        a=f.add_axes([.08+.48*i,.09,.4,.41]);y=np.log2(nn*ml.P.values);a.hexbin(x+r.uniform(-.05,.05,len(x)),y+r.uniform(-.1,.1,len(x)),gridsize=48,bins='log',cmap=matplotlib.colors.LinearSegmentedColormap.from_list('c',['#ffffff',c,'#12233a']),mincnt=1,lw=.1,extent=(-7,6,0,16))
        a.set_xlim(-7,6);a.set_ylim(0,16);a.set_title(ti);a.set_xlabel(t('compression (log₂)','压缩度（log₂）'));a.set_ylabel(t('utility (log₂)','效用（log₂）'))
        a.text(-6.6,14.2,f'ρ = {spearmanr(x,y)[0]:.3f}' if i==0 else 'ρ = %.3f'%E6['retro']['null'][0],fontsize=19,fontweight='bold')
    save(f,'02_shared_factor')
def design():
    f,ax=plt.subplots(figsize=(11,4.7));f.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02);ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,4.7)
    f.text(.03,.965,t('How the test avoids hindsight','如何避免“事后诸葛亮”'),fontsize=16,fontweight='bold',va='top');f.text(.03,.885,t('Measure a theorem when it is born, then wait and count who uses it.','在定理诞生时测量它，然后等待，再数一数谁用了它。'),fontsize=10.5,color=MUT,va='top')
    ax.plot([.6,10.4],[1.95,1.95],color='#9c9c9c',lw=2.2,zorder=1)
    for x,s in((1.6,t('year T','第 T 年')),(4,t('T + 1','T + 1')),(6.4,t('T + 2','T + 2')),(8.8,t('T + 3','T + 3'))): ax.scatter([x],[1.95],s=70,color='white',ec=INK,lw=1.6,zorder=3);ax.text(x,1.62,s,ha='center',va='top',fontsize=10.5,color=MUT)
    box(ax,.35,2.45,2.5,1.1,t('Birth: measure proof length,\nstatement length, area','诞生：测量证明长度、\n陈述长度、所属领域'),'#fde8dc',OR,fs=10.5);arr(ax,(1.6,2.44),(1.6,2.08),OR)
    box(ax,7.45,2.45,2.7,1.1,t('Outcome: cited in new proofs\nby other contributors?','结果：是否被其他人的\n新证明引用？'),'#e0edfb',BL,fs=10.5);arr(ax,(8.8,2.44),(8.8,2.08),BL)
    ax.annotate('',(7.35,3),(2.95,3),arrowprops=dict(arrowstyle='-|>',lw=1.8,color=MUT));ax.text(5.15,3.14,t('no later information crosses this gap','后来的信息不会倒流回来'),ha='center',fontsize=10.5)
    box(ax,.35,.2,4.95,1.0,t('set.mm (Metamath): 15,276 theorems\n8 yearly cohorts, 2016–2023 · 3-year follow-up','set.mm（Metamath）：15,276 个定理\n2016–2023 年共 8 批 · 追踪 3 年'),'#f3f5f8','#c4cad3',fs=10.5);box(ax,5.7,.2,4.95,1.0,t('Mathlib (Lean 4): 31,677 theorems\n3 half-yearly cohorts, 2023–2024 · 2-year follow-up','Mathlib（Lean 4）：31,677 个定理\n2023–2024 年共 3 批（每半年一批）· 追踪 2 年'),'#f3f5f8','#c4cad3',fs=10.5)
    save(f,'03_design')
def quint():
    f,axs=plt.subplots(1,2,figsize=(11,5.4),sharey=True);f.subplots_adjust(top=.76,bottom=.15,left=.08,right=.97,wspace=.08)
    head(f,t('More compression at birth does not mean more reuse','诞生时压缩度更高，并不意味着更常被复用'),t('Share of new theorems later reused by others, after sorting each cohort into five equal groups by compression.','每一批新定理按压缩度排序并分成五等份，比较各组后来被他人复用的比例。'))
    for ax,d,c,ti in((axs[0],CI['setmm_quintiles_of_I'],BL,t('set.mm: reuse falls','set.mm：复用率下降')),(axs[1],CI['mathlib_quintiles_of_I'],AQ,t('Mathlib: essentially flat','Mathlib：基本持平'))):
        v=[100*d[str(i)]['reused'] for i in range(5)];ax.bar(range(5),v,.66,color=c)
        for i,q in enumerate(v): ax.text(i,q+.5,f'{q:.1f}%',ha='center',fontsize=11)
        ax.set_xticks(range(5),t(['least\ncompressed','2','3','4','most\ncompressed'],['压缩度\n最低','2','3','4','压缩度\n最高']));ax.set_title(ti);ax.grid(axis='y',color=GR,lw=.7);ax.set_axisbelow(True);ax.set_ylim(0,24);ax.tick_params(length=0)
    axs[0].set_ylabel(t('reused by others (%)','后来被他人复用（%）'));save(f,'04_quintiles')
def cohorts():
    f,axs=plt.subplots(1,2,figsize=(11,5.2),sharey=True,gridspec_kw=dict(width_ratios=[8,3.6]));f.subplots_adjust(top=.74,bottom=.13,left=.08,right=.97,wspace=.06)
    head(f,t('The result holds year after year in set.mm, and fades in Mathlib','在 set.mm 中年年如此，在 Mathlib 中则几乎消失'),t('AUC of each birth feature for later reuse. 0.5 is a coin flip; below 0.5 means larger values go with less reuse.','各项诞生特征预测日后复用的 AUC。0.5 相当于抛硬币；低于 0.5 表示数值越大，复用越少。'))
    for ax,g,ti in((axs[0],co,t('set.mm, by birth year','set.mm，按诞生年份')),(axs[1],mc,t('Mathlib, by half-year','Mathlib，按半年'))):
        T=sorted(g['T'].unique())
        for k,c,m,l in(('I',BL,'o',t('compression','压缩度')),('lP',OR,'D',t('proof length','证明长度')),('lS',AQ,'s',t('statement length','陈述长度'))): ax.plot(range(len(T)),[roc_auc_score(g[g['T']==q].n_ext>0,g[g['T']==q][k]) for q in T],m+'-',color=c,ms=8,lw=2,label=l,mec='white')
        ax.axhline(.5,color=MUT,lw=1);ax.set_xticks(range(len(T)),[str(q) if g is co else str(q)[:7] for q in T]);ax.set_title(ti);ax.grid(axis='y',color=GR,lw=.7);ax.set_ylim(.1,.62);ax.margins(x=.12 if g is mc else .06)
    axs[0].set_ylabel('AUC');axs[0].text(-.35,.512,t('chance','随机水平'),fontsize=9.5,color=MUT);axs[0].legend(frameon=False,ncol=3,loc='upper left',fontsize=10,bbox_to_anchor=(0,1.0));save(f,'05_cohorts')
def predict():
    q=pd.read_csv(R+'e3_forward_auc.csv',index_col=0)['mean']
    it=[('statement + proof',"陈述 + 证明",'intrinsic (stmt+proof)'),('+ area and contributor','再加领域与贡献者','context+intrinsic'),('statement only','只看陈述','statement'),('proof length only','只看证明长度','P only'),('area and contributor only','只看领域与贡献者','context'),('compression measures only','只看压缩度','compression'),('uses seen by year end','年底前已有的引用','early use')]
    f,ax=plt.subplots(figsize=(11,5.4));f.subplots_adjust(top=.8,bottom=.13,left=.24,right=.95)
    head(f,t('In set.mm, reuse is partly foreseeable at birth','在 set.mm 中，复用在诞生时就能部分预见'),t('Models trained only on earlier cohorts, tested on 2019–2023. Bars are 95% intervals. Mathlib: 0.58 with cruder features.','模型只用更早的批次训练，在 2019–2023 年上测试。横线为 95% 区间。Mathlib 用较粗的特征只有 0.58。'))
    for i,(e,z,k) in enumerate(it[::-1]):
        lo,hi=F3['E3_ci'][k];c=BL if k not in('early use','compression') else '#8a94a3';ax.plot([lo,hi],[i,i],color=c,lw=2.5,solid_capstyle='round');ax.scatter([q[k]],[i],s=110,color=c,ec='white',lw=1.5,zorder=3);ax.text(q[k],i+.24,f'{q[k]:.2f}',ha='center',fontsize=10.5)
    ax.set_yticks(range(7),[t(e,z) for e,z,_ in it[::-1]]);ax.tick_params(axis='y',length=0,labelcolor=INK);ax.set_xlim(.48,.88);ax.set_ylim(-.5,6.6);ax.axvline(.5,color=MUT,lw=1);ax.text(.503,6.4,t('chance','随机水平'),fontsize=9.5,color=MUT);ax.grid(axis='x',color=GR,lw=.7);ax.set_axisbelow(True);ax.set_xlabel('AUC');save(f,'06_prediction')
def hind():
    h=pd.read_csv(R+'e5_hindsight.csv',index_col=0);T=[1,3,6,9,12,18,24];z=h.loc[['c%d'%x for x in T]];v=h.loc['context+intrinsic']
    f,ax=plt.subplots(figsize=(11,5.2));f.subplots_adjust(top=.8,bottom=.13,left=.08,right=.97)
    head(f,t('Two years of watching roughly match one look at birth','观察两年，大致相当于诞生时看一眼'),t('Predicting reuse in years 3–4 after birth, set.mm. Shaded bands are 95% intervals; they overlap by month 24.','set.mm：预测诞生后第 3–4 年的复用。阴影为 95% 区间，到第 24 个月时已经重叠。'))
    ax.axhspan(v.lo,v.hi,color=OR,alpha=.1,lw=0);ax.axhline(v.auc,color=OR,lw=2.2);ax.fill_between(T,z.lo,z.hi,color=BL,alpha=.15,lw=0);ax.plot(T,z.auc,'o-',color=BL,lw=2.2,ms=8,mec='white')
    ax.text(.7,v.auc+.012,t(f'model using birth features only: {v.auc:.2f}',f'只用诞生特征的模型：{v.auc:.2f}'),fontsize=11);ax.text(13,.655,t('counting the uses seen so far','统计截至当时的引用'),fontsize=11);ax.text(24,z.auc.iloc[-1]-.035,f'{z.auc.iloc[-1]:.2f}',ha='center',fontsize=10.5)
    ax.axhline(.5,color=MUT,lw=1);ax.text(22.6,.507,t('chance','随机水平'),fontsize=9.5,color=MUT);ax.set_xticks(T);ax.set_ylim(.46,.89);ax.set_xlabel(t('months of observation after birth','诞生后的观察时间（月）'));ax.set_ylabel('AUC');ax.grid(axis='y',color=GR,lw=.7);save(f,'07_hindsight')
def scaling():
    s=pd.read_csv(R+'a6_summary.csv');b=pd.read_csv(R+'a6b_summary.csv');c=co.copy();c['b']=pd.cut(c.P,[1,2,4,8,16,32,64,128]);q=c.groupby('b',observed=True).agg(P=('P','median'),n=('n_ext','mean'))
    f,ax=plt.subplots(figsize=(11,6));f.subplots_adjust(top=.82,bottom=.12,left=.09,right=.97)
    head(f,t('Longer patterns recur less, whether or not anyone named them','越长的模式越少重现，不管有没有人给它命名'),t('Unnamed proof fragments decline at least as fast as named lemmas, so curation is not needed to explain the trend.','未命名的证明片段下降得至少同样快，所以不需要用“库的筛选”来解释这一趋势。'))
    for x,y,cl,m,l in((q.P,q.n,BL,'o',t('named lemmas','已命名的引理')),(b.k,b.n,OR,'D',t('unnamed fragments, corrected control','未命名片段（修正后的对照）')),(s.k,s.n,AQ,'s',t('unnamed fragments, first control (biased)','未命名片段（最初的对照，有偏差）'))): w=(x>=2)&(y>0);ax.plot(x[w],y[w],m+'-',color=cl,ms=8,lw=2.2,label=l,mec='white')
    ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks([2,4,8,16,32,64,128],['2','4','8','16','32','64','128']);ax.set_yticks([.001,.01,.1,1,10],['0.001','0.01','0.1','1','10']);ax.minorticks_off();ax.set_xlabel(t('size (proof steps)','大小（证明步数）'));ax.set_ylabel(t('average later uses by others, 3 years','此后 3 年被他人使用的平均次数'));ax.grid(color=GR,lw=.7);ax.legend(frameon=False);save(f,'08_scaling')
def nulls():
    e=E1['E1_cited'];rows=[(t('Mathlib, written proof','Mathlib，书面证明'),E6['retro']['rho_V_I'],E6['retro']['null'][0],E6['retro']['rho_n_I']),(t('set.mm, written proof','set.mm，书面证明'),e['wrapped']['rho_V_I'],e['wrapped']['null_mean'],e['wrapped']['rho_n_I']),(t('set.mm, unfolded proof','set.mm，展开证明'),e['unfolded']['rho_V_I'],e['unfolded']['null_mean'],e['unfolded']['rho_n_I'])]
    f,ax=plt.subplots(figsize=(11,4.9));f.subplots_adjust(top=.7,bottom=.14,left=.2,right=.96)
    head(f,t('Shuffling the citations leaves the correlation in place','把引用打乱，相关性依然存在'),t('Compare each blue dot with its orange diamond. Against citations alone, compression correlates negatively.','比较每行的蓝点和橙色菱形。如果只与引用数比较，压缩度其实呈负相关。'))
    for i,(l,o,n,r) in enumerate(rows[::-1]):
        for x,y,c,m,la in((o,i-.15,BL,'o',t('compression vs utility','压缩度与效用')),(n,i+.15,OR,'D',t('same, citations shuffled','同上，引用数打乱')),(r,i,AQ,'s',t('compression vs citations alone','压缩度与引用数'))):
            ax.scatter([x],[y],s=95,color=c,marker=m,label=la if i==0 else None,zorder=3);ax.text(x+(.03 if x>0 else -.03),y,f'{x:.3f}' if x>0 else f'−{-x:.2f}',va='center',ha='left' if x>0 else 'right',fontsize=10)
    ax.axvline(0,color=MUT,lw=1);ax.set_yticks(range(3),[r[0] for r in rows[::-1]]);ax.tick_params(axis='y',length=0,labelcolor=INK);ax.set_ylim(-.5,2.5);ax.set_xlim(-.45,1.08);ax.grid(axis='x',color=GR,lw=.7);ax.set_axisbelow(True);ax.set_xlabel('Spearman ρ');ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(-.02,1),fontsize=10.5);save(f,'09_null')
def verdict():
    C=[(t('The published-style correlation is mostly arithmetic','那种“强相关”主要是算术产物'),2,2),(t('Compression at birth does not positively predict reuse','诞生时的压缩度不能正向预测复用'),2,2),(t('Longer statements are reused less','陈述越长，复用越少'),2,2),(t('Compression predicts less reuse (reversal)','压缩度反向预测复用'),2,0),(t('Reuse is foreseeable at birth (AUC about 0.8)','复用在诞生时可以预见（AUC 约 0.8）'),2,0),(t('Celebrated and heavily used theorems are different','著名定理与常用定理不是同一批'),2,1)]
    f,ax=plt.subplots(figsize=(11,5.6));f.subplots_adjust(left=.02,right=.98,top=.98,bottom=.02);ax.axis('off');ax.set_xlim(0,11);ax.set_ylim(0,5.6);f.text(.03,.965,t('What holds, and where','哪些结论成立，在哪里成立'),fontsize=16,fontweight='bold',va='top')
    for x,s in((7.65,'set.mm'),(9.75,'Mathlib')): ax.text(x,4.72,s,ha='center',fontsize=12,fontweight='bold')
    for i,(s,a,b) in enumerate(C):
        y=4.1-i*.72;ax.plot([.3,10.8],[y+.36,y+.36],color=GR,lw=1);ax.text(.35,y,s,va='center',fontsize=11.5)
        for x,v in((7.65,a),(9.75,b)): T,fc,ec=((t('not found','未复现'),'#fde8dc',OR),(t('not tested','未检验'),'white','#9c9c9c'),(t('supported','得到支持'),'#e0edfb',BL))[v];box(ax,x-.85,y-.24,1.7,.48,('✓ ' if v==2 else '✕ ' if v==0 else '– ')+T,fc,ec,fs=10.5)
    save(f,'10_verdict')
def gif():
    from PIL import Image
    r=np.random.default_rng(3);x=np.log2(ml.P/ml.S).values;n=ml.n.values;P=np.log2(ml.P.values);sh=[n]+[r.permutation(n) for _ in range(3)];rho=[spearmanr(x,np.log2(k)+P)[0] for k in sh]
    ix=r.choice(len(ml),2600,replace=False);jx,jy=r.uniform(-.08,.08,(2,len(ix)));Y=[np.log2(k[ix])+P[ix]+jy for k in sh]
    f,ax=plt.subplots(figsize=(8,5.4),dpi=95);f.subplots_adjust(top=.8,bottom=.12,left=.1,right=.97);f.text(.03,.97,t('Shuffle who gets cited. The correlation barely moves.','随机打乱引用数，相关性几乎不变'),fontsize=15,fontweight='bold',va='top');cap=f.text(.03,.885,'',fontsize=11,color=MUT,va='top')
    sc=ax.scatter(x[ix]+jx,Y[0],s=7,color=BL,alpha=.4,lw=0);tx=ax.text(-6.6,14.3,'',fontsize=22,fontweight='bold');ax.set_xlim(-7,6);ax.set_ylim(-.5,16);ax.set_xlabel(t('compression (log₂ proof / statement)','压缩度（log₂ 证明 / 陈述）'));ax.set_ylabel(t('utility (log₂ citations × proof)','效用（log₂ 引用数 × 证明长度）'));fr=[];du=[]
    def shot(d): f.canvas.draw();fr.append(Image.fromarray(np.asarray(f.canvas.buffer_rgba())[...,:3].copy()).quantize(48));du.append(d)
    for i in range(4):
        cap.set_text(t('Mathlib, 77,405 cited theorems: real citation counts','Mathlib，77,405 个被引用的定理：真实引用数') if i==0 else t(f'Random shuffle {i}: every theorem gets another theorem\'s citations',f'第 {i} 次随机打乱：每个定理换上别的定理的引用数'));sc.set_offsets(np.c_[x[ix]+jx,Y[i]]);sc.set_color(BL if i==0 else OR);tx.set_text(f'ρ = {rho[i]:.3f}');shot(2200)
        k=(i+1)%4;cap.set_text(t('shuffling…','正在打乱……') if k else t('back to the real data…','回到真实数据……'));tx.set_text('ρ = …')
        for a in np.linspace(0,1,11)[1:-1]: a=a*a*(3-2*a);sc.set_offsets(np.c_[x[ix]+jx,(1-a)*Y[i]+a*Y[k]]);shot(60)
    fr[0].save(f'../figures/{"zh" if ZH else "en"}/shuffle.gif',save_all=True,append_images=fr[1:],duration=du,loop=0,optimize=False);plt.close(f);print([round(q,4) for q in rho])
if __name__=='__main__':
    for ZH in(False,True):
        os.makedirs(f'../figures/{"zh" if ZH else "en"}',exist_ok=True)
        for g in(landscape,shared,design,quint,cohorts,predict,hind,scaling,nulls,verdict,gif): g()

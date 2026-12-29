"""Reconstruct BAIRF analysis from paired, pseudonymised assessment records.
Run: python analysis.py --data PATH --out outputs
No misconduct labels: all detection and agreement metrics are descriptive.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import argparse, json, platform
from pathlib import Path
import numpy as np, pandas as pd, scipy, sklearn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t, ttest_rel, wilcoxon, shapiro, spearmanr, pearsonr, binomtest, zscore
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, cohen_kappa_score

def main(data, out):
 out=Path(out); out.mkdir(parents=True,exist_ok=True); figs=out/'figures'; figs.mkdir(exist_ok=True)
 rng=np.random.default_rng(42); d=pd.read_csv(data)
 q=[f'q{i}' for i in range(1,31)]
 assert set(d.label)=={0,1} and len(d)==544 and d.studentid.nunique()==272
 assert not d.isna().any().any() and not d.duplicated(['studentid','label']).any()
 assert d[q].isin([0,1]).all().all() and (d[q].sum(axis=1)==d.grade).all() and (d.time_seconds>0).all() and (d.grade>0).all()
 u=d[d.label==0].set_index('studentid'); s=d[d.label==1].set_index('studentid').loc[u.index]; n=len(u)
 assert len(s)==n and set(u.index)==set(s.index)
 G=u.grade-s.grade; T=u.time_seconds-s.time_seconds; R=(u.grade.rank(method='average',ascending=False)-s.grade.rank(method='average',ascending=False)).abs()/n
 P=u.grade/u.time_seconds-s.grade/s.time_seconds
 features=pd.DataFrame({'RPG':G/s.grade,'DeltaT':T,'DeltaPE':P,'RIS':R})
 X=StandardScaler().fit_transform(features)
 # Characterise differences (two-sided, descriptive paired comparison)
 results=[]
 for k,a,b in [('Grade',u.grade,s.grade),('Time (s)',u.time_seconds,s.time_seconds)]:
  x=a-b; lo,hi=t.interval(.95,n-1,loc=x.mean(),scale=scipy.stats.sem(x))
  tt=ttest_rel(a,b); w=wilcoxon(x); sh=shapiro(x)
  results.append(dict(variable=k,supervised_mean=b.mean(),supervised_sd=b.std(),unsupervised_mean=a.mean(),unsupervised_sd=a.std(),mean_difference=x.mean(),ci_low=lo,ci_high=hi,t=tt.statistic,p=tt.pvalue,dz=x.mean()/x.std(),wilcoxon_W=w.statistic,wilcoxon_p=w.pvalue,shapiro_W=sh.statistic,shapiro_p=sh.pvalue))
 paired=pd.DataFrame(results); paired.to_csv(out/'paired_results.csv',index=False)
 r=features.copy(); r['PE supervised']=s.grade/s.time_seconds; r['PE unsupervised']=u.grade/u.time_seconds
 r.agg(['mean','std','min','max']).T.to_csv(out/'feature_summary.csv')
 corr=[]
 for k,a,b in [('Grade rank, across sessions',u.grade,s.grade),('Grade vs time, unsupervised',u.grade,u.time_seconds),('Grade vs time, supervised',s.grade,s.time_seconds)]:
  v=spearmanr(a,b); corr.append(dict(comparison=k,rho=v.statistic,p=v.pvalue))
 pd.DataFrame(corr).to_csv(out/'session_correlations.csv',index=False)
 # Item-level paired differences, exact McNemar with Holm correction; labels do not encode cognitive categories
 items=[]
 for j in q:
  a=u[j];b=s[j]; plus=int(((a==1)&(b==0)).sum());minus=int(((a==0)&(b==1)).sum()); diff=100*(a-b).mean()
  pv=binomtest(plus,plus+minus,.5).pvalue if plus+minus else 1.
  items.append(dict(item=j,supervised_pct=100*b.mean(),unsupervised_pct=100*a.mean(),gain_pp=diff,unsup_only_correct=plus,sup_only_correct=minus,mcnemar_p=pv))
 item=pd.DataFrame(items); ix=np.argsort(item.mcnemar_p.to_numpy()); adj=np.minimum(1,np.maximum.accumulate(item.mcnemar_p.to_numpy()[ix]*(len(ix)-np.arange(len(ix))))); item['holm_p']=np.empty(len(ix)); item.loc[ix,'holm_p']=adj
 item.to_csv(out/'item_results.csv',index=False)
 boots=G.to_numpy()[rng.integers(n,size=(2000,n))].mean(axis=1)*100/30
 pca=PCA().fit(X); Y=pca.transform(X)
 pd.DataFrame({'component':np.arange(1,5),'variance_fraction':pca.explained_variance_ratio_,'cumulative':np.cumsum(pca.explained_variance_ratio_)}).to_csv(out/'pca_variance.csv',index=False)
 pd.DataFrame(pca.components_.T,index=features.columns,columns=[f'PC{i}' for i in range(1,5)]).to_csv(out/'pca_loadings.csv')
 # All scores oriented to greater divergence. 10% is a display/flag budget, not prevalence.
 def high(a,p=.9): return np.asarray(a)>=np.quantile(a,p)
 def isof(seed=42, contamination=.1):
  m=IsolationForest(n_estimators=100,random_state=seed,contamination=contamination).fit(X)
  return -m.score_samples(X),m.predict(X)==-1
 def lof(k):
  m=LocalOutlierFactor(n_neighbors=k,contamination=.1).fit(X)
  return -m.negative_outlier_factor_,m.get_params()
 f,fb=isof(); l,_=lof(20)
 Z=np.column_stack([zscore(f),zscore(l),zscore(R)])
 bari=Z.mean(axis=1); bb=high(bari); lb=high(l)
 # Robustly oriented statistical comparators, not independent ground truth.
 euclid=np.linalg.norm(X,axis=1); maxabs=np.max(np.abs(X),axis=1); cov=np.cov(X,rowvar=False,ddof=1); maha=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i', X, np.linalg.pinv(cov), X)))
 scores={'IF':f,'LOF':l,'RIS':R.to_numpy(),'BARI':bari,'Euclidean z-distance':euclid,'Max absolute z':maxabs,'Mahalanobis distance':maha}
 def cmp(a,b,am=None,bm=None):
  a=np.asarray(a); b=np.asarray(b); am=high(a) if am is None else am; bm=high(b) if bm is None else bm
  intersect=int((am&bm).sum()); union=int((am|bm).sum())
  return dict(rho=float(spearmanr(a,b).statistic),n_selected=int(am.sum()),n_reference=int(bm.sum()),intersection=intersect,reference_coverage=intersect/int(bm.sum()),jaccard=intersect/union,kappa=float(cohen_kappa_score(am,bm)))
 agreement=[]
 for a,b in [('IF','LOF'),('IF','BARI'),('LOF','BARI'),('RIS','BARI'),('Euclidean z-distance','BARI'),('Max absolute z','BARI'),('Mahalanobis distance','BARI')]:
  agreement.append(dict(method=a,reference=b,**cmp(scores[a],scores[b])))
 pd.DataFrame(agreement).to_csv(out/'agreement.csv',index=False)
 # Quantify incremental selection differences without treating BARI or baselines as ground truth.
 basic_masks=[high(euclid),high(maxabs),high(maha)]
 union=np.logical_or.reduce(basic_masks); shared=np.logical_and.reduce(basic_masks)
 pd.DataFrame([dict(comparison='Union of three distance baselines',baseline_n=int(union.sum()),bari_n=int(bb.sum()),shared=int((union&bb).sum()),bari_only=int((bb&~union).sum()),baseline_only=int((union&~bb).sum())),
               dict(comparison='Intersection of three distance baselines',baseline_n=int(shared.sum()),bari_n=int(bb.sum()),shared=int((shared&bb).sum()),bari_only=int((bb&~shared).sum()),baseline_only=int((shared&~bb).sum()))]).to_csv(out/'baseline_union.csv', index=False)
 # Feature-definition sensitivity, distinct from removing an already-computed BARI component.
 # Refit scaling, IF and LOF; hold reference settings fixed, compare each revised score to reference BARI.
 fsens=[]
 for label, cols, absolute, direct_ris in [
  ('Reference',list(features.columns),False,True),
  ('Omit RIS from detectors only',['RPG','DeltaT','DeltaPE'],False,True),
  ('Omit RIS from detectors and composite',['RPG','DeltaT','DeltaPE'],False,False),
  ('Omit RPG from detectors',['DeltaT','DeltaPE','RIS'],False,True),
  ('Omit DeltaT from detectors',['RPG','DeltaPE','RIS'],False,True),
  ('Omit DeltaPE from detectors',['RPG','DeltaT','RIS'],False,True),
  ('Replace RPG with signed grade difference',list(features.columns),True,True)]:
  v=features[cols].copy()
  if absolute: v['RPG']=G
  XX=StandardScaler().fit_transform(v)
  ff=-IsolationForest(n_estimators=100,random_state=42,contamination=.1).fit(XX).score_samples(XX)
  ll=-LocalOutlierFactor(n_neighbors=20,contamination=.1).fit(XX).negative_outlier_factor_
  terms=[zscore(ff),zscore(ll)]
  if direct_ris: terms.append(zscore(R))
  aa=np.mean(terms,axis=0)
  fsens.append(dict(setting=label,detector_features=';'.join('SignedGradeDifference' if absolute and z=='RPG' else z for z in cols),direct_RIS=direct_ris,**cmp(aa,bari)))
 pd.DataFrame(fsens).to_csv(out/'feature_definition_sensitivity.csv',index=False)

 ablations=[]
 for label,w in [('Equal', [1,1,1]),('Double IF',[2,1,1]),('Double LOF',[1,2,1]),('Double RIS',[1,1,2]),('Omit IF',[0,1,1]),('Omit LOF',[1,0,1]),('Omit RIS',[1,1,0])]:
  a=Z@np.array(w)/sum(w)
  ablations.append(dict(setting=label,weights=':'.join(map(str,w)),**cmp(a,bari)))
 pd.DataFrame(ablations).to_csv(out/'bari_sensitivity.csv',index=False)
 sens=[]
 for c in [.05,.10,.15,.20]:
  a,am=isof(contamination=c)
  sens.append(dict(method='IF',parameter=c,reference='IF 10%',**cmp(a,f,am,fb)))
  sens.append(dict(method='IF',parameter=c,reference='BARI P90',**cmp(a,bari,am,bb)))
 for k in [5,10,20,30,40,50]:
  a,_=lof(k); am=high(a)
  sens.append(dict(method='LOF',parameter=k,reference='LOF k20',**cmp(a,l,am,lb)))
  sens.append(dict(method='LOF',parameter=k,reference='BARI P90',**cmp(a,bari,am,bb)))
 for p in [.70,.75,.80,.90,.95]:
  sens.append(dict(method='BARI',parameter=p,reference='BARI P90',**cmp(bari,bari,high(bari,p),bb)))
 pd.DataFrame(sens).to_csv(out/'threshold_neighbour_sensitivity.csv',index=False)
 seedres=[]
 for seed in range(20):
  a,am=isof(seed)
  seedres.append(dict(seed=seed,**cmp(a,f,am,fb)))
 pd.DataFrame(seedres).to_csv(out/'if_seed_sensitivity.csv',index=False)
 # K-means fitted in full feature space, PCA only for visualization.
 # Resample *students* jointly; fit scaler and k-means on bootstrap data, predict all original points.
 cluster=[]; cluster_models={}; stability=[]; group_stability=[]; group_quality=[]
 samples=rng.integers(n,size=(200,n))
 for k in range(2,11):
  m=KMeans(n_clusters=k,n_init=20,random_state=42).fit(X); labs=m.labels_; cluster_models[k]=(m,labs)
  aris=[]
  # Report group IDs consistently by reference mean RPG. Match each group to its
  # best Jaccard counterpart in each alternative partition (not a one-to-one assignment).
  if k in (5,6):
   order=sorted(np.unique(labs),key=lambda l:features.RPG.to_numpy()[labs==l].mean())
   sils=silhouette_samples(X,labs)
   for g,lid in enumerate(order,1):
    mask=labs==lid
    group_quality.append(dict(k=k,group=g,n=int(mask.sum()),RPG=float(features.RPG.to_numpy()[mask].mean()),mean_silhouette=float(sils[mask].mean()),negative_silhouette_fraction=float((sils[mask]<0).mean())))
  for b, idx in enumerate(samples):
   sc=StandardScaler().fit(features.iloc[idx]); XX=sc.transform(features)
   mm=KMeans(n_clusters=k,n_init=10,random_state=42+b).fit(XX[idx]); pred=mm.predict(XX); val=adjusted_rand_score(labs,pred); aris.append(val)
   stability.append(dict(k=k,bootstrap=b,ARI=val))
   if k in (5,6):
    oob=np.ones(n,dtype=bool); oob[np.unique(idx)]=False
    def jbest(a, candidate, restriction):
     a=a&restriction
     if not a.any(): return np.nan
     return max(np.count_nonzero(a&(candidate==c)&restriction)/np.count_nonzero(a|((candidate==c)&restriction)) for c in np.unique(candidate))
    for g,lid in enumerate(order,1):
     mask=labs==lid
     group_stability.append(dict(k=k,group=g,bootstrap=b,jaccard_full=jbest(mask,pred,np.ones(n,dtype=bool)),jaccard_oob=jbest(mask,pred,oob),oob_reference_n=int((mask&oob).sum())))

  cluster.append(dict(k=k,silhouette=silhouette_score(X,labs),DB=davies_bouldin_score(X,labs),CH=calinski_harabasz_score(X,labs),min_cluster=int(np.bincount(labs).min()),ARI_median=np.median(aris),ARI_q025=np.quantile(aris,.025),ARI_q975=np.quantile(aris,.975)))
 ct=pd.DataFrame(cluster); ct.to_csv(out/'clustering.csv',index=False); pd.DataFrame(stability).to_csv(out/'cluster_bootstrap.csv',index=False)
 gs=pd.DataFrame(group_stability); gs.to_csv(out/'clusterwise_bootstrap.csv',index=False)
 gq=pd.DataFrame(group_quality); group_summary=[]
 for (k,g), sub in gs.groupby(['k','group']):
  full=sub.jaccard_full; held=sub.jaccard_oob.dropna()
  group_summary.append(dict(k=k,group=g,full_median=full.median(),full_q025=full.quantile(.025),full_q975=full.quantile(.975),full_below_050=float((full<.5).mean()),oob_valid=len(held),oob_median=held.median(),oob_q025=held.quantile(.025),oob_q975=held.quantile(.975)))
 gq.merge(pd.DataFrame(group_summary),on=['k','group']).to_csv(out/'clusterwise_stability_summary.csv',index=False)
 best=int(ct.loc[ct.silhouette.idxmax(),'k']); labs=cluster_models[best][1]
 # Deterministic relabel by ascending RPG; labels exploratory.
 ordered=sorted(np.unique(labs),key=lambda l:features.RPG.to_numpy()[labs==l].mean())
 lmap={l:i+1 for i,l in enumerate(ordered)}; lab=np.array([lmap[l] for l in labs])
 profiles=features.assign(cluster=lab,BARI=bari,upper_decile=bb).groupby('cluster').agg(n=('RPG','size'),RPG=('RPG','mean'),RIS=('RIS','mean'),DeltaT=('DeltaT','mean'),DeltaPE=('DeltaPE','mean'),BARI=('BARI','mean'),upper_decile_n=('upper_decile','sum'))
 profiles.to_csv(out/'cluster_profiles.csv')
 ward=[]
 for k in range(2,11):
  w=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(X)
  ward.append(dict(k=k,silhouette=silhouette_score(X,w),DB=davies_bouldin_score(X,w),CH=calinski_harabasz_score(X,w),ARI_vs_kmeans=adjusted_rand_score(cluster_models[k][1],w),min_cluster=int(np.bincount(w).min())))
 pd.DataFrame(ward).to_csv(out/'ward_comparison.csv',index=False)
 # Aggregate outputs only; never write student-level rankings.
 summary={'n_students':n,'n_records':len(d),'item_mean_gain_pp':item.gain_pp.mean(),'item_bootstrap_CI':list(np.quantile(boots,[.025,.975])),'positive_items':int((item.gain_pp>0).sum()),'negative_items':int((item.gain_pp<0).sum()),'holm_significant_items':int((item.holm_p<.05).sum()),'best_k_by_silhouette':best,'software':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'matplotlib':matplotlib.__version__}}
 (out/'summary.json').write_text(json.dumps(summary,indent=2))
 plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':600,'axes.labelsize':11})
 def save(fig,name): fig.tight_layout(); fig.savefig(figs/name,dpi=600,bbox_inches='tight',facecolor='white');plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(8,3.6))
 for ax,k,a,b in [(axs[0],'Score (0–30)',u.grade,s.grade),(axs[1],'Completion time (s)',u.time_seconds,s.time_seconds)]:
  ax.boxplot([b,a],tick_labels=['Supervised','Unsupervised'],patch_artist=True,boxprops={'facecolor':'#dce6f0'},medianprops={'color':'#224b75'});ax.set_ylabel(k)
 save(fig,'Fig2_sessions.png')
 fig,ax=plt.subplots(figsize=(8,3.7)); vals=item.gain_pp; ax.bar(np.arange(1,31),vals,color=np.where(vals>=0,'#356a96','#b44e4d')); ax.axhline(vals.mean(),ls='--',color='black',label=f'Mean: {vals.mean():.2f} pp');ax.axhline(0,color='gray',lw=.7); ax.set(xlabel='Question',ylabel='Accuracy difference (pp)',xticks=np.arange(1,31,2));ax.legend(frameon=False);save(fig,'Fig3_items.png')
 fig,ax=plt.subplots(figsize=(5.6,4.2));ax.scatter(s.grade.rank(ascending=False),u.grade.rank(ascending=False),s=13,alpha=.5,color='#356a96');ax.plot([1,n],[1,n],ls='--',color='gray');ax.set(xlabel='Supervised rank',ylabel='Unsupervised rank');save(fig,'Fig4_ranks.png')
 fig,ax=plt.subplots(figsize=(5.6,4.2));ax.scatter(Y[:,0],Y[:,1],s=17,alpha=.55,color='#356a96');ax.set(xlabel=f'PC1 ({100*pca.explained_variance_ratio_[0]:.1f}%)',ylabel=f'PC2 ({100*pca.explained_variance_ratio_[1]:.1f}%)');save(fig,'Fig5_pca.png')
 fig,ax=plt.subplots(figsize=(6.2,3.8));ax.hist(bari,bins=24,color='#356a96',edgecolor='white');ax.axvline(np.quantile(bari,.9),color='#a34236',ls='--',label='P90 (illustrative cutoff)');ax.set(xlabel='Continuous BARI (standardised components)',ylabel='Students');ax.legend(frameon=False);save(fig,'Fig6_bari.png')
 fig,ax=plt.subplots(figsize=(6.3,3.8));ax.plot(ct.k,ct.silhouette,marker='o',color='#356a96',label='Silhouette');ax.set(xlabel='Number of clusters (K)',ylabel='Silhouette coefficient',xticks=ct.k);ax.set_ylim(0,.45);ax2=ax.twinx();ax2.plot(ct.k,ct.ARI_median,color='#a34236',marker='s',ls='--',label='Median bootstrap ARI');ax2.set_ylabel('Median adjusted Rand index');ax2.set_ylim(0,1);ax.legend(loc='lower left',frameon=False);ax2.legend(loc='upper right',frameon=False);save(fig,'Fig7_clustering.png')
 # Conceptual workflow: analytic steps only, no implied causal or diagnostic validation.
 from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
 fig,ax=plt.subplots(figsize=(9,5.5)); ax.set_xlim(0,9); ax.set_ylim(0,5.5); ax.axis('off')
 def box(x,y,w,h,title,body,fc='#eef3f8',edge='#356a96'):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.045,rounding_size=0.08',facecolor=fc,edgecolor=edge,linewidth=1.25))
  ax.text(x+w/2,y+h*.69,title,ha='center',va='center',fontsize=10.5,fontweight='bold',color='#18354d')
  ax.text(x+w/2,y+h*.30,body,ha='center',va='center',fontsize=9.3,color='#263845',linespacing=1.18)
 def arrow(x1,y1,x2,y2):
  ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=12,lw=1.3,color='#4e6476',shrinkA=0,shrinkB=0))
 box(0.15,4.15,2.6,1.02,'Paired assessment records','U first; S one month later\n272 students, 544 records')
 box(3.2,4.15,2.6,1.02,'Pair and verify','Match student IDs; check\n30 binary items and grades')
 box(6.25,4.15,2.6,1.02,'Feature construction','RPG, ΔT, ΔPE, RIS\nStandardise per cohort')
 arrow(2.75,4.66,3.2,4.66);arrow(5.8,4.66,6.25,4.66)
 # branch from validated records to paired statistics; from features to modelling 
 box(.15,2.52,2.6,1.05,'Paired description','Grade, elapsed time,\nitem differences and ranks')
 box(3.2,2.52,2.6,1.05,'Anomaly ranking','IF, LOF and RIS → BARI\nDistance baselines')
 box(6.25,2.52,2.6,1.05,'Exploratory structure','PCA for display\nK-means; Ward comparison')
 # Orthogonal connectors; source branch from verification bottom to left description.
 ax.plot([4.5,4.5,1.45],[4.15,3.86,3.86],color='#4e6476',lw=1.3); arrow(1.45,3.86,1.45,3.57)
 ax.plot([7.55,7.55,4.50],[4.15,3.83,3.83],color='#4e6476',lw=1.3); arrow(4.50,3.83,4.50,3.57); arrow(7.55,3.83,7.55,3.57)
 box(.15,.76,2.6,1.02,'Effect description','Paired tests, uncertainty,\nHolm-adjusted item tests',fc='#f4f5f6',edge='#647687')
 box(3.2,.76,2.6,1.02,'Stress tests','Thresholds, weights, seeds,\nneighbours, feature ablations',fc='#f4f5f6',edge='#647687')
 box(6.25,.76,2.6,1.02,'Stability checks','Internal indices, global ARI,\ncluster-wise Jaccard',fc='#f4f5f6',edge='#647687')
 for x in [1.45,4.5,7.55]:arrow(x,2.52,x,1.78)
 ax.text(4.5,.32,'Output: descriptive behavioural divergence; no causal or misconduct inference',ha='center',va='center',fontsize=10.4,fontweight='bold',color='#18354d')
 save(fig,'Fig1_BAIRF_workflow.png')
 print(json.dumps(summary,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',default='outputs');a=p.parse_args();main(a.data,a.out)

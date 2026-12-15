"""Descriptive checks on a reconstructed cohort, NOT an independent test."""
from calibrate_heads import ROOT,SPEECH,np,pd,torch,build_stage2,GroupShuffleSplit,DS,collate,predict,load_head,logit,sigmoid,json
from sklearn.metrics import confusion_matrix,roc_auc_score,average_precision_score,brier_score_loss
torch.set_num_threads(3)
meta=pd.read_csv(SPEECH/'data/meta.csv')
meta['fid']=meta.index
fd=SPEECH/'feats/wavlm_base_plus'
idx=None
sizes={int(p.stem):p.stat().st_size for p in fd.glob('*.pt') if p.stem.isdigit()}
meta=meta[meta.fid.isin(list(sizes))].copy()
meta['group']=meta.dataset.astype(str)+'_'+meta.patient_id.astype(str)
records=[]
for h in json.loads((ROOT/'model/heads.json').read_text())['heads']:
    task=h['task']
    sub,Y,_,_=build_stage2(meta,task)
    tr,va=next(GroupShuffleSplit(1,test_size=.2,random_state=0).split(sub,groups=sub.group))
    assert not set(sub.group.iloc[tr]) & set(sub.group.iloc[va])
    evidence=json.loads((SPEECH/f'results/{task}.json').read_text())
    print(task,'reconstructed vs reported validation counts',len(va),evidence['n_val'],flush=True)
    # Cohort provenance is uncertain. This is a descriptive stress test only.
    original_n=len(va)
    # Only include the input modality this head sees on the phone.
    va=va[(sub.dataset.iloc[va].values=='bmd_hs')==(h['category']=='cardiac')]
    cohort=sub.iloc[va].groupby("disease").sample(frac=1,random_state=42).groupby("disease").head(100)
    va=cohort.index.to_numpy()
    va=va[np.argsort(sub.fid.iloc[va].map(sizes).values)]
    model,ck=load_head(SPEECH/f'checkpoints/stage2/{task}.pt')
    loader=torch.utils.data.DataLoader(DS(sub.iloc[va],Y[va],fd,idx),batch_size=16,collate_fn=collate)
    truth,p=predict(model,loader,'cpu')
    y=truth[:,0].astype(int)
    cal=h['calibration']
    scores=sigmoid(cal['scale']*logit(p[:,0])+cal['bias'])
    def ratio(n,d):return n/d if d else None
    for threshold in [.35,.65]:
        tn,fp,fn,tp=confusion_matrix(y,scores>=threshold,labels=[0,1]).ravel()
        se,sp=ratio(tp,tp+fn),ratio(tn,tn+fp)
        records.append(dict(task=task,reported_n=evidence["n_val"],reconstructed_n=original_n,threshold=threshold,N=len(y),pos=y.sum(),groups=sub.group.iloc[va].nunique(),tn=tn,fp=fp,fn=fn,tp=tp,
            accuracy=(tp+tn)/len(y),balanced=(se+sp)/2 if None not in [se,sp] else None,sensitivity=se,specificity=sp,
            precision=ratio(tp,tp+fp),F1=ratio(2*tp,2*tp+fp+fn),FPR=ratio(fp,fp+tn),FNR=ratio(fn,fn+tp),
            AUROC=roc_auc_score(y,scores) if len(set(y))>1 else None,AUPRC=average_precision_score(y,scores) if y.sum() else None,
            Brier=brier_score_loss(y,scores),ECE=sum(abs((scores[m]-y[m]).sum()) for i in range(10) if (m:=(scores*10).astype(int)==i).any())/len(y)))
    pd.DataFrame(records).to_csv(ROOT/'audit/descriptive-cohort.csv',index=False)
    print(task,len(y),y.sum(),se,sp,flush=True)

import json, numpy as np, pandas as pd
BANDMAP={'0':'B3','1':'B2','2':'B1'}  # JSON index -> thesis band
MET=['degree','strength','clustering','betweenness','eigenvector','participation']
FS={'full':('Parcel level',4950),'network28':('Network level',28),'graph_global':('Global graph',6),'graph_nodal':('Nodal graph',600)}
rows=[]
for k,(nm,nf) in FS.items():
    J=json.load(open(f'classification_results_{k}_standard.json'))
    for c in J:
        for b in J[c]:
            for m,r in J[c][b].items():
                rows.append(dict(fs=nm,fskey=k,nfeat=nf,comp={'mag':'magnitude','phase':'phase'}[c],band=BANDMAP[b],measure='',model=m,**{x:r[x] for x in r if x not in('model_path','band_label')}))
J=json.load(open('classification_results_graph_nodal_by_metric_standard.json'))
for c in J:
    for b in J[c]:
        for mt,d in J[c][b].items():
            for m,r in d.items():
                rows.append(dict(fs='Single nodal measure',fskey='bymetric',nfeat=100,comp={'mag':'magnitude','phase':'phase'}[c],band=BANDMAP[b],measure=MET[int(mt.split('_')[1])-1],model=m,**{x:r[x] for x in r if x not in('model_path','band_label','metric_index')}))
df=pd.DataFrame(rows)
df['TP']=np.round(df.test_recall*19).astype(int); df['TN']=np.round(df.test_specificity*38).astype(int)
df['FN']=19-df.TP; df['FP']=38-df.TN
MODELNAME={'LogReg':'Logistic regression','SVM':'Support vector machine','RandomForest':'Random forest','XGBoost':'XGBoost','MLP':'Multilayer perceptron'}

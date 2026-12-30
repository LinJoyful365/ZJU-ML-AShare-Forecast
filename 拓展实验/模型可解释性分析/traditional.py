"""传统模型、树路径 SHAP、折内分块置换和所有模型共用的单日遮挡。"""
from common import *
import sklearn, scipy, xgboost, joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor,DMatrix

REPS=16
BLOCK=20

def models():
    return [make_pipeline(StandardScaler(),Ridge(alpha=1000)),
        RandomForestRegressor(n_estimators=100,max_depth=5,min_samples_leaf=30,max_features=.6,
                               n_jobs=1,random_state=42),
        XGBRegressor(n_estimators=60,max_depth=2,learning_rate=.04,min_child_weight=30,
                     subsample=.85,colsample_bytree=.8,reg_lambda=10,n_jobs=1,random_state=42)]

def permute(model,data,orders,y,last):
    # 同组特征共用相同的块次序。保留各块内部顺序，不跨折。
    defs=[[l] for l in range(31)]+[np.flatnonzero(FIDX==j) for j in range(6)]
    out=[]
    for cols in defs:
        reps=np.repeat(data[None,:,:],REPS,axis=0)
        shuffled=data[orders]
        reps[:,:,cols]=shuffled[:,:,cols]
        out.append(reps)
    matrix=np.concatenate(out,axis=0).reshape(-1,31)
    vals=model.predict(matrix).astype(float).reshape(len(defs),REPS,-1)
    err=abs(last*(1+vals/100)-y)
    return np.stack([err.mean(2),(100*err/y).mean(2)],axis=-1)

def main():
    if xgboost.__version__!='3.4.1' or sklearn.__version__!='1.10.0':
        raise RuntimeError('请使用配有 xgboost 3.4.1 和 scikit-learn 1.10.0 的传统模型环境，避免覆盖同配置重建结果。')
    print(sklearn.__version__,scipy.__version__,xgboost.__version__)
    versions=dict(sklearn=sklearn.__version__,scipy=scipy.__version__,xgboost=xgboost.__version__,
                numpy=np.__version__,python=sys.version.split()[0],block=BLOCK,reps=REPS)
    (RAW/'versions.json').write_text(json.dumps(versions,indent=2),encoding='utf8')
    vals,perms,importance,route=[],[],[],[]
    for k,(i,j) in enumerate(FOLDS,1):
        data=F[i:j]; x=X[i:j]; y=Y[i:j]; last=P[i:j]
        z=Z[:i].clip(-.1,.1)*100
        out={}
        rng=np.random.default_rng(301+k)
        blocks=[np.arange(a,min(a+BLOCK,len(y))) for a in range(0,len(y),BLOCK)]
        orders=np.stack([np.concatenate([blocks[q] for q in rng.permutation(len(blocks))]) for _ in range(REPS)])
        assert np.array_equal(np.sort(orders),np.tile(np.arange(len(y)),(REPS,1)))
        masked=ablated(x).reshape(-1,14)
        masked_feat=full_features(masked)
        rule=rules.fit(X[:i],Y[:i])
        ref,_,_,v11,normal_eval=rules.branches(x,rule)
        refm,_,_,vm,nm=rules.branches(masked,rule)
        out['V5_y']=100*(ref/last-1)
        out['V5_occ']=100*(ref[:,None]-refm.reshape(-1,13))/last[:,None]
        out['V11_y']=100*(v11/last-1)
        out['V11_masked']=100*(vm.reshape(-1,13)/last[:,None]-1)
        out['normal_masked']=nm.reshape(-1,13)
        np.testing.assert_allclose(ref,OLD['V5'][i-400:j-400],atol=1e-12,rtol=0)
        np.testing.assert_array_equal(normal_eval,normal[i:j])
        for a in range(i,j):
            tag='大涨延续' if jump[a] else '方向反转' if swing[a] else '末日价'
            route.append(dict(window=a,fold=k,规则=tag,末价=P[a],单日涨跌百分数=R[a,-1]*100,
                三日涨跌百分数=orig.G['momentum'][a,0]*100,训练大涨数=jump[:i].sum(),
                训练波动数=swing[:i].sum(),延续系数百分数=100*rule['gain'],反转系数百分数=100*rule['base'],
                预测修正百分数=out['V5_y'][a-i],预测价格=ref[a-i],实际价格=Y[a]))
        imps=[];pv=[]
        for name,model in zip(ML,models()):
            model.fit(F[:i],z)
            pred=model.predict(data).astype(float)
            out[name+'_y']=pred
            out[name+'_occ']=pred[:,None]-model.predict(masked_feat).astype(float).reshape(-1,13)
            estimate=last*(1+pred/100)
            loss=metric(y,estimate)
            pv.append(permute(model,data,orders,y,last)-loss[:2])
            if name=='Ridge':
                imp=model[-1].coef_
                out['linear']=model[0].transform(data)*imp
                out['linear_base']=np.full(len(y),model[-1].intercept_)
                np.testing.assert_allclose(out['linear'].sum(1)+out['linear_base'],pred,atol=1e-10)
            elif name=='RF':imp=model.feature_importances_
            else:
                booster=model.get_booster()
                imp=model.feature_importances_
                dm=DMatrix(data,nthread=1)
                # XGBoost 自带精确 TreeSHAP，末列为期望基准收益率。
                phi=booster.predict(dm,pred_contribs=True,approx_contribs=False).astype(float)
                out['phi']=phi[:,:-1];out['phi_base']=phi[:,-1]
                np.testing.assert_allclose(phi.sum(1),pred,atol=5e-6,rtol=0)
                booster.save_model(RAW/f'xgb_{k}.ubj')
            imps.append(imp)
            print('fold',k,name,'max abs deviation',abs(estimate-OLD[name][i-400:j-400]).max(),flush=True)
        importance.append(np.stack(imps));perms.append(np.stack(pv))
        vals.append(out)
    combine={key:np.concatenate([v[key] for v in vals]) for key in vals[0]}
    np.savez_compressed(RAW/'traditional.npz',**combine,imp=np.stack(importance),perm=np.stack(perms))
    save('V5逐窗决策路径',route)
    print('complete',np.shape(perms))
if __name__=='__main__': main()

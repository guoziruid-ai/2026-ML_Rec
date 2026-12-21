from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--reference',default='exp004_l2_005'); ap.add_argument('--experiments',nargs='+'); ap.add_argument('--output-dir',default='outputs/comparison/feature_engineering'); args=ap.parse_args()
    root=ROOT/'outputs/experiments'; output=ROOT/args.output_dir; output.mkdir(parents=True,exist_ok=True)
    names=args.experiments or [p.name for p in sorted(root.glob('exp*')) if p.name[3:6].isdigit() and 21<=int(p.name[3:6])<=39 and (p/'ncf_validation_metrics.json').exists()]
    names=list(dict.fromkeys([args.reference,*names]))
    raw=pd.read_csv(ROOT/'data/raw/train.csv'); split=pd.read_csv(root/args.reference/'internal_split_ids.csv').set_index('id')['split'].sort_index()
    assert split.index.is_unique and set(split.index)==set(raw.id) and set(split)=={'fit','val'}
    frame=raw.join(split,on='id'); fit=frame[frame.split=='fit']; val=frame[frame.split=='val'].copy()
    uc=val.user_id.map(fit.user_id.value_counts()).fillna(0); ic=val.item_id.map(fit.item_id.value_counts()).fillna(0)
    val['user_group']=pd.cut(uc,[-1,0,20,50,100,200,np.inf],labels=['0','1-20','21-50','51-100','101-200','201+'])
    val['item_group']=pd.cut(ic,[-1,0,5,20,100,np.inf],labels=['Cold','1-5','6-20','21-100','101+'])
    rows=[]; grouped=[]; ref_sq=None
    for name in names:
        folder=root/name
        if not (folder/'ncf_validation_metrics.json').exists():
            print('SKIP incomplete',name); continue
        assert split.equals(pd.read_csv(folder/'internal_split_ids.csv').set_index('id')['split'].sort_index()),name
        pred=pd.read_csv(folder/'ncf_val_predictions.csv'); assert pred.id.is_unique and set(pred.id)==set(val.id),name
        aligned=val.merge(pred,on='id',validate='one_to_one',sort=False)
        assert np.allclose(aligned.rating,aligned.rating_true) and np.isfinite(aligned.rating_pred).all() and aligned.rating_pred.between(1,5).all(),name
        error=(aligned.rating_pred-aligned.rating).to_numpy(); sq=error**2
        if ref_sq is None: ref_sq=sq.copy()
        aligned['sq']=sq; aligned['delta_sse']=ref_sq-sq
        metrics=json.loads((folder/'ncf_validation_metrics.json').read_text()); score=float(np.sqrt(sq.mean()))
        assert abs(score-metrics['best_val_rmse'])<1e-5,name
        cfg=yaml.safe_load((ROOT/'configs/experiments'/f'{name}.yaml').read_text())
        rows.append({'experiment':name,'rmse':score,'mae':np.abs(error).mean(),'best_epoch':metrics['best_epoch'],'parameters':metrics['trainable_parameters'],'rmse_gain':np.sqrt(ref_sq.mean())-score,'preprocessing':json.dumps(cfg.get('preprocessing',{}),sort_keys=True),'embedding_l2':cfg['training'].get('embedding_l2',0)})
        for group in ['user_group','item_group','rating']:
            for label,g in aligned.groupby(group,observed=True):
                grouped.append({'experiment':name,'group_type':group,'group':str(label),'samples':len(g),'rmse':np.sqrt(g.sq.mean()),'delta_sse':g.delta_sse.sum()})
    summary=pd.DataFrame(rows).sort_values('rmse'); groups=pd.DataFrame(grouped)
    summary.to_csv(output/'feature_comparison.csv',index=False); groups.to_csv(output/'feature_group_comparison.csv',index=False)
    print(summary.to_string(index=False)); print('Saved:',output)
    fig,ax=plt.subplots(figsize=(10,max(4,len(summary)*.38))); ax.barh(summary.experiment,summary.rmse); ax.invert_yaxis(); ax.set_xlabel('Validation RMSE (lower is better)'); ax.bar_label(ax.containers[0],fmt='%.6f',padding=3,fontsize=8); ax.set_xlim(0,summary.rmse.max()*1.14); fig.tight_layout(); fig.savefig(output/'overall_rmse.png',dpi=180); plt.close(fig)
    for kind in ['user_group','item_group','rating']:
        g=groups[groups.group_type==kind]; top=list(dict.fromkeys([args.reference,*summary.experiment.head(3)])); g=g[g.experiment.isin(top)]; fig,ax=plt.subplots(figsize=(10,5))
        for name,sub in g.groupby('experiment',sort=False): ax.plot(sub.group,sub.rmse,marker='o',label=name)
        ax.set_ylabel('RMSE'); ax.set_xlabel(kind); ax.legend(fontsize=8); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output/f'{kind}_rmse.png',dpi=180); plt.close(fig)

if __name__=='__main__': main()

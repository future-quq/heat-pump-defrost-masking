"""Generate paper-facing tables from actual results, without refitting."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.models.s3_strict import ROOT,R,PG,GB,NN,DUR,KS
from src.models.protocol import TARGETS

def report():
    if (ROOT/'SHA256SUMS_RELEASE').exists() or (ROOT/'SHA256SUMS_SPRINT3').exists():
        raise RuntimeError('Frozen output')
    def read(name):
        return pd.read_csv(R/f'sprint3_{name}.csv')
    main=read('strict_pretrigger')
    old=pd.read_csv(R/'sprint2_main_metrics.csv')
    both=old.merge(main,on=['scheme','model','n','n_rec'],suffixes=('_zero','_strict'),validate='one_to_one')
    assert len(both)==21
    names=['交付 kJ','缺口 kJ','峰值 kW','恢复 s']
    for t in TARGETS:
        both[t+'_MAE_change_on_adding_zero']=both[t+'_MAE_zero']-both[t+'_MAE_strict']
    both.to_csv(R/'sprint3_trigger_comparison.csv',index=False)
    text=['# Sprint 3 数值附表','按事件汇总。方括号为站点、事件双层 bootstrap 的 95% 区间。方法与解释见 [实验记录](../SPRINT3.md)。']
    def table(title,header,rows):
        text.extend(['',title,'','| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|'])
        for r in rows:
            text.append('| '+' | '.join(map(str,r))+' |')
    def ci(row,col):
        n=3 if col.startswith(('aux','F1','AUROC')) else 1
        return f"{row[col]:.{n}f} [{row[col+'_lo']:.{n}f}, {row[col+'_hi']:.{n}f}]"
    for sc,label in [('S1_to_S2','跨冬季'),('FewShot','新站前 20 例标定'),('LOSO','整站留出'),('S1_to_S2_paired','限定五站训练的跨冬季敏感性分析')]:
        x=main[main.scheme==sc]
        text.extend(['',f'## {label}',f"总事件 {x.n.iloc[0]}，恢复时间未删失 {x.n_rec.iloc[0]}。PG-Duration 为探索性附加模型。"])
        for t,name in zip(TARGETS,names):
            table('### '+name,['模型','MAE','RMSE','P95 绝对误差'],
                ([r.model]+[ci(r,t+'_'+v) for v in ('MAE','RMSE','P95')] for _,r in x.iterrows()))
        table('### 触发后十分钟内恢复',['模型','F1','AUROC'],
              ([r.model,ci(r,'F1'),ci(r,'AUROC')] for _,r in x.iterrows()))
        x=both[both.scheme==sc]
        if len(x):
            table('### 零点敏感性，MAE 按严格历史 / 含零点排列',['模型']+names,
                  ([r.model]+[f"{r[t+'_MAE_strict']:.3f} / {r[t+'_MAE_zero']:.3f}" for t in TARGETS] for _,r in x.iterrows()))
    for pool,label in [('common80','相同测试事件'),('available','各自全部有效测试事件')]:
        curve=read('learning_curve')
        table('## 标定曲线，'+label,['K','模型','测试数']+[n+' MAE' for n in names[:3]],
              ([r.K,r.model,r.n]+[ci(r,t+'_MAE') for t in TARGETS[:3]] for _,r in curve[curve.pool==pool].iterrows()))
    pair=read('attribution')
    table('## 共同测试集的配对收益，正号代表后者降误差',['K','原模型','对照后模型']+names[:3],
        ([r.K,r.before,r.after]+[ci(r,t+'_MAE') for t in TARGETS[:3]] for _,r in pair[pair.pool=='common80'].iterrows()))
    p=read('pareto')
    table('## 后验融合与最小投影，星号为网格内非支配点',['评估','来源','路线','权重','不可行 %','交付 MAE','缺口 MAE','前沿'],
          ([r.scheme,r.source,r.route,r.alpha,f'{r.impossible_pct:.2f}',f'{r.del10_kJ_MAE:.1f}',f'{r.deficit_kJ_MAE:.1f}','★' if r.nondominated else ''] for r in p.itertuples()))
    e=read('duration')
    table('## 极端缺热分层，阈值只用于评价',['评估','模型','分位','事件','交付 MAE','缺口 MAE','十分钟净负命中 / 总数','除霜内负供热召回','十分钟内负供热召回'],
          ([r.scheme,r.model,r['quantile'],r.n,f'{r.del10_kJ_MAE:.1f}',f'{r.deficit_kJ_MAE:.1f}',f'{r.hits} / {r.true_negative_heat}',f'{r.defrost_any_recall:.2%}',f"{r['10min_any_recall']:.2%}"] for _,r in e[e.model.isin([PG,DUR])].iterrows()))
    mc=read('uncertainty')
    sub=mc[mc.metric.str.startswith(('paired','flip'))].groupby(['metric','error','flow_fraction','deltaT_K']).agg({'nominal':'first','q025':'min','q975':'max'}).reset_index()
    table('## 全库扰动，两档待机界限下 95% 模拟区间的包络',['指标','误差','风量','温差 K','原值','下端','上端'],
          ([r.metric,r.error,f'{r.flow_fraction:.0%}',r.deltaT_K,f'{r.nominal:.3f}',f'{r.q025:.3f}',f'{r.q975:.3f}'] for r in sub.itertuples()))
    table('## 部署漂移，训练集固定，重算输入、评价标签与新站标定',['评估','目标','量','原值','下端','中位','上端','为正比例'],
          ([r.scheme,r.target,r.quantity]+[f'{v:.2f}' for v in [r.nominal,r.lo,r.median,r.hi]]+[f'{r.positive_fraction:.1%}'] for r in read('deployment_drift').itertuples()))
    (R/'sprint3_tables.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

if __name__=='__main__':
    report()

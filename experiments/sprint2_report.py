"""Build readable point estimates and site/event percentile intervals, plus engineering checks."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.models.protocol import R,MODELS,TARGETS,check_frozen

def main():
    check_frozen()
    labels={'LOSO':'A · 整站留出','S1_to_S2':'B · 冻结跨冬季','FewShot':'C · 前 20 例标定',
            'S1_to_S2_paired':'补充 B · 仅双冬季站训练'}
    merged=pd.concat([pd.read_csv(R/'sprint2_main_metrics.csv'),pd.read_csv(R/'sprint2_paired_winter.csv')])
    text=['# Sprint 2 全部主指标与 95% 区间','',
          '括号内为 1,000 次站点、事件两级 Bootstrap 百分位区间。各折先生成独立预测，再按事件汇总。误差越小越好，AUROC、F1 越高越好。P95 为绝对误差的 95 分位。','']
    def fmt(r,k):
        n=3 if 'kW' in k or k in ['F1','AUROC'] else 1
        return f"{r[k]:.{n}f} ({r[k+'_lo']:.{n}f}–{r[k+'_hi']:.{n}f})"
    for key,label in labels.items():
        frame=merged[(merged.scheme==key)&merged.model.isin(MODELS)]
        text.extend([f'## {label}', '',f"共 {frame.n.iloc[0]:,} 个事件，其中 {frame.n_rec.iloc[0]:,} 个观测到恢复。",''])
        for k,title in zip(TARGETS,['10 min 交付热量（kJ）','10 min 正缺口（kJ）','除霜段辅热峰值（kW）','除霜退出至恢复（s，仅已恢复）']):
            text.extend(['### '+title,'','| 模型 | MAE | RMSE | P95 |','|---|---:|---:|---:|'])
            for r in frame.to_dict('records'):
                text.append('| '+r['model']+' | '+' | '.join(fmt(r,k+'_'+m) for m in ['MAE','RMSE','P95'])+' |')
            text.append('')
        text.extend(['### 自触发起 10 min 内恢复（含右删失）','','| 模型 | AUROC | F1 |','|---|---:|---:|'])
        for r in frame.to_dict('records'):
            text.append('| '+r['model']+' | '+fmt(r,'AUROC')+' | '+fmt(r,'F1')+' |')
        text.append('')
    (R/'sprint2_all_metrics.md').write_text('\n'.join(text),encoding='utf-8')
    p=pd.read_csv(R/'sprint2_pairs_weather.csv')
    a,b=p.on_massflow_kg_s,p.off_massflow_kg_s
    # Symmetric two-factor product decomposition of effective specific sensible heat and mass flow.
    heat_a=p.on_del_def_kW/a
    heat_b=p.off_del_def_kW/b
    volume=(a-b)*(heat_a+heat_b)/2
    enthalpy=(heat_a-heat_b)*(a+b)/2
    np.testing.assert_allclose(volume+enthalpy,p.on_del_def_kW-p.off_del_def_kW)
    flow=pd.DataFrame(dict(on=p.on_event_id,off=p.off_event_id,flow_term_kW=volume,
            specific_heat_delivery_term_kW=enthalpy,strip_change_kW=p.on_aux_def_kW-p.off_aux_def_kW,
            residual_change_kW=volume+enthalpy-p.on_aux_def_kW+p.off_aux_def_kW))
    flow.to_csv(R/'sprint2_airflow_decomposition.csv',index=False)
    print(flow.mean(numeric_only=True))
    m=pd.read_csv(R/'sprint2_by_site.csv')
    m=m[m.scheme=='FewShot']
    v=[]
    for name,g in m.groupby('model'):
        for k in TARGETS[:3]:
            before=np.average(g[k+'_zero_same_test'],weights=g.n)
            after=np.average(g[k+'_MAE'],weights=g.n)
            v.append(dict(model=name,target=k,before=before,after=after,improvement_pct=100*(1-after/before)))
    print(pd.DataFrame(v).round(3).to_string(index=False))
    pd.DataFrame(v).to_csv(R/'sprint2_calibration.csv',index=False)

if __name__=='__main__':
    main()

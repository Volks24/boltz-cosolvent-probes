#!/usr/bin/env python3
"""Audita confianza frente a proximidad o coincidencias con el ligando del cristal.

Ejecutar desde cualquier directorio: python scripts/08_confidence_audit.py
No modifica resultados anteriores. No interpreta scores como probabilidades.
"""
import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from silc_boltz.config import load_config

METRICS = {'probe_plddt': 1, 'probe_pae': -1, 'iptm': 1,
           'confidence_score': 1, 'complex_iplddt': 1, 'complex_ipde': -1,
           'complex_plddt': 1, 'complex_pde': -1, 'ptm': 1}
KEY = ['run', 'model']


def auc(y, score):
    y, score = np.asarray(y, bool), np.asarray(score, float)
    p, n = y.sum(), (~y).sum()
    return (rankdata(score)[y].sum() - p*(p+1)/2)/(p*n) if p and n else np.nan


def cluster_ci(frame, hit, boot, rng):
    """IC de tasa por copia; remuestrea casos completos (sondas/modelos dependientes)."""
    if frame.empty:
        return np.nan, np.nan
    t = frame.assign(_hit=np.asarray(hit, float)).groupby('case_id')._hit.agg(['sum', 'count'])
    if len(t) < 2:
        return np.nan, np.nan
    k, n = t['sum'].to_numpy(), t['count'].to_numpy()
    ix = rng.integers(0, len(t), (boot, len(t)))
    return np.quantile(k[ix].sum(axis=1)/n[ix].sum(axis=1), [.025, .975])


def rate_row(g, selected, cutoff, boot, rng):
    if 'probe' in g and not g.empty:
        assert g.probe.nunique()==1, 'No mezclar sondas'
    valid = g[np.isfinite(g.min_dist)]
    chosen = valid.loc[selected.reindex(valid.index, fill_value=False)]
    y = chosen.min_dist.le(cutoff)
    lo, hi = cluster_ci(chosen, y, boot, rng)
    total_hits = valid.min_dist.le(cutoff).sum()
    return dict(n_available=len(valid), n_selected=len(chosen), n_cases=chosen.case_id.nunique(),
                n_hit=int(y.sum()), coverage=len(chosen)/len(valid) if len(valid) else np.nan,
                hit_rate=y.mean(), false_placement_rate=1-y.mean(),
                recall=y.sum()/total_hits if total_hits else np.nan,
                ci_low=lo, ci_high=hi, median_distance=chosen.min_dist.median())


def load(set_name):
    cfg = load_config(ROOT / 'config' / f'{set_name}.yaml')
    folder = cfg['results_dir']
    runs = pd.read_csv(folder / 'probe_runs.csv')
    copies = pd.read_csv(folder / 'probe_copies.csv')
    sites = pd.read_csv(folder / 'reference_sites.csv')
    assert not runs.duplicated(KEY).any(), 'Clave run/model duplicada'
    assert not copies.duplicated(KEY + ['probe_chain']).any(), 'Copia duplicada'
    # Un ligando de otra cadena sin sitio en la cadena evaluada no es una referencia util.
    sites['site_valid'] = sites.n_site_res.gt(0)
    sites['set'] = set_name
    good = set(sites.loc[sites.lig_match.isin(cfg['qc']['lig_match_ok']) & sites.site_valid, 'case_id'])
    ok = (runs.status.eq('ok') & runs.case_id.isin(good)
          & runs.align_rmsd.le(cfg['qc']['max_align_rmsd'])
          & runs.seq_identity.ge(cfg['qc']['min_seq_identity']))
    qc = []
    for model, g in runs.groupby('model'):
        qc.append(dict(set=set_name, model=int(model), n_input=len(g), n_qc=int(ok.loc[g.index].sum()),
                       n_cases_qc=g.loc[ok.loc[g.index], 'case_id'].nunique()))
    meta = ['case_id', 'probe', 'conc', 'holo', 'align_rmsd', 'seq_identity']
    merged = copies.merge(runs.loc[ok, KEY + meta + [m for m in METRICS if m not in copies]],
                          on=KEY, validate='many_to_one')
    assert np.isfinite(merged.min_dist).all(), 'Distancia ausente'
    merged['set'] = set_name
    # Audita cobertura de la foto guardada frente a archivos actuales, sin releer estructuras.
    files = subprocess.run(['rg', '--files', set_name.capitalize(), '-g', 'confidence_*.json'],
                           cwd=ROOT, text=True, capture_output=True, check=True).stdout.splitlines()
    current = {str(Path(p).with_name(Path(p).name.removeprefix('confidence_')).with_suffix('.pdb')) for p in files}
    index = pd.read_csv(folder / 'index.csv')
    measured = index.merge(runs[KEY], on=KEY, validate='one_to_one')
    covered = len(current.intersection(measured.pdb_path))
    manifest = dict(set=set_name, indexed=len(index), measured=len(runs), current_confidence_files=len(current),
                    measured_in_current=covered, current_not_measured=len(current)-covered,
                    inputs={p.name: dict(bytes=p.stat().st_size,
                            mtime_utc=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat())
                            for p in [folder/'probe_runs.csv', folder/'probe_copies.csv', folder/'reference_sites.csv']},
                    qc=cfg['qc'], additional_qc='n_site_res > 0',
                    n_reference_cases_empty_site=int(sites.n_site_res.eq(0).sum()))
    return merged, qc, manifest, sites


def selection_rows(g, cutoff):
    """Elegir sin cristal; oracle solo sirve de techo retrospectivo de localizacion."""
    if 'probe' in g and not g.empty:
        assert g.probe.nunique()==1, 'No mezclar sondas'
    rows = []
    by = g.groupby(KEY, sort=True)
    oracle = by.min_dist.min()
    random = by.min_dist.apply(lambda x: x.le(cutoff).mean())
    rows.append(dict(strategy='random_copy_expected', n_predictions=len(random), hit_rate=random.mean(),
                     median_distance=np.nan, n_tied_predictions=np.nan))
    rows.append(dict(strategy='oracle_nearest_crystal', n_predictions=len(oracle), hit_rate=oracle.le(cutoff).mean(),
                     median_distance=oracle.median(), n_tied_predictions=np.nan))
    for metric, sign in [('probe_plddt', 1), ('probe_pae', -1)]:
        finite = g[np.isfinite(g[metric])].copy()
        finite['_score'] = sign * finite[metric]
        # Orden estable por cadena para resolver empates sin consultar el cristal.
        ordered = finite.sort_values(KEY + ['_score', 'probe_chain'], ascending=[True, True, False, True])
        selected = ordered.drop_duplicates(KEY)
        best = finite.groupby(KEY)._score.transform('max')
        ties = finite[finite._score.eq(best)].groupby(KEY).size().gt(1).sum()
        rows.append(dict(strategy=f'max_confidence_{metric}', n_predictions=len(selected),
                         hit_rate=selected.min_dist.le(cutoff).mean(),
                         median_distance=selected.min_dist.median(), n_tied_predictions=int(ties)))
        # Mismo denominador para comparar estrategias. Sin score = abstencion, no acierto.
        rows[-1].update(n_predictions=len(oracle), n_selected=len(selected),
                        n_abstained=len(oracle)-len(selected),
                        conditional_hit_rate=selected.min_dist.le(cutoff).mean(),
                        hit_rate=selected.min_dist.le(cutoff).sum()/len(oracle))
    return rows


def interaction_audit(data, boot, rng, out):
    """Cruza las coincidencias quimicas ya calculadas por el paso 7 (muestra 0)."""
    rows, coverage = [], []
    for state in ['apo', 'holo']:
        for conc in [1, 3, 5]:
            folder = ROOT/f'results_{state}/hotspots'/f'x{conc}'
            sites_path, pairs_path = folder/'matches_sites.csv.gz', folder/'ti_pairs.csv'
            if not sites_path.exists() or not pairs_path.exists():
                coverage.append(dict(set=state, conc=conc, status='missing_step7'))
                continue
            sites = pd.read_csv(sites_path)
            assert sites.correct.isin([True, False]).all()
            flags = sites.groupby(KEY+['probe_chain']).correct.any().rename('chemical_match').reset_index()
            pairs = pd.read_csv(pairs_path)
            eligible = pairs[pairs.n_pos.gt(0)][['case_id', 'probe', 'conc']].drop_duplicates()
            copies = data[(data['set']==state) & (data.conc==conc) & data.model.eq(0)]
            g = copies.merge(eligible, on=['case_id','probe','conc'], validate='many_to_one')
            for probe, g in g.groupby('probe'):
                n_before = len(g)
                g = g.merge(flags, on=KEY+['probe_chain'], validate='one_to_one')
                coverage.append(dict(set=state, probe=probe, conc=conc, status='ok', n_eligible=n_before,
                                     n_with_step7=len(g)))
                for name, selected in [('all', pd.Series(True, index=g.index)),
                                       ('plddt_ge70', g.probe_plddt.ge(70)),
                                       ('plddt_ge90', g.probe_plddt.ge(90)),
                                       ('pae_le5', g.probe_pae.le(5)),
                                       ('plddt_ge90_and_pae_le5', g.probe_plddt.ge(90)&g.probe_pae.le(5))]:
                    chosen = g[selected]
                    lo, hi = cluster_ci(chosen, chosen.chemical_match, boot, rng)
                    rows.append(dict(set=state, probe=probe, conc=conc, filter=name, n_selected=len(chosen),
                                     n_cases=chosen.case_id.nunique(), n_match=int(chosen.chemical_match.sum()),
                                     chemical_match_rate=chosen.chemical_match.mean(), ci_low=lo, ci_high=hi,
                                     proximity_2A_rate=chosen.min_dist.le(2).mean()))
    pd.DataFrame(rows).to_csv(out/'interaction_confidence.csv', index=False)
    pd.DataFrame(coverage).to_csv(out/'interaction_coverage.csv', index=False)
    return pd.DataFrame(rows)


def confidence_curve(labels, scores):
    """Umbrales de score completos; conserva juntos todos los empates."""
    labels=np.asarray(labels,bool);scores=np.asarray(scores,float)
    if len(labels)!=len(scores) or not len(labels) or not np.isfinite(scores).all():
        raise ValueError('Etiquetas y scores finitos deben tener el mismo largo no vacio')
    order=np.argsort(-scores,kind='stable');s=scores[order];y=labels[order]
    ends=np.r_[np.flatnonzero(s[:-1]!=s[1:]),len(s)-1]
    selected=ends+1;tp=np.cumsum(y)[ends];fp=selected-tp
    p=int(y.sum());n=len(y)-p
    d=pd.DataFrame(dict(threshold=s[ends],n_selected=selected,tp=tp,fp=fp,
                        tn=n-fp,fn=p-tp,retained_fraction=selected/len(y),
                        precision=tp/selected,recall=tp/p if p else np.full(len(tp),np.nan),
                        fpr=fp/n if n else np.full(len(fp),np.nan)))
    start=dict(threshold=np.inf,n_selected=0,tp=0,fp=0,tn=n,fn=p,
               retained_fraction=0.,precision=np.nan,recall=0. if p else np.nan,fpr=0. if n else np.nan)
    return pd.concat([pd.DataFrame([start]),d],ignore_index=True)


def empirical_score_curve(labels,scores):
    """ROC empirica completa, con N constante y conteos por score distinto."""
    curve=confidence_curve(labels,scores)
    n=len(labels);p=int(np.asarray(labels,bool).sum())
    curve['point_kind']=np.where(np.isinf(curve.threshold),'roc_origin','empirical_threshold')
    curve['n_evaluated']=n;curve['n_positive_truth']=p;curve['n_negative_truth']=n-p
    curve['n_classified_positive']=curve.n_selected
    curve['n_classified_negative']=n-curve.n_selected
    return curve.drop(columns=['n_selected','retained_fraction'])


def dashboard_empirical_data(out):
    """Empaqueta arrays de score/TP/FP por condicion para compartir un HTML liviano."""
    data=pd.read_csv(Path(out)/'empirical_curves.csv')
    data=data[data.scope.eq('all_models')&data.chemistry.eq('all_valid')].copy()
    columns=['probe','state','dataset','tag','conc','threshold','point_kind','n_evaluated','tp','fp','tn','fn','recall','fpr']
    data=data[columns].reset_index(drop=True)
    if not data[['tp','fp','tn','fn']].sum(axis=1).eq(data.n_evaluated).all():raise ValueError('N empirico inconsistente')
    groups=[];base_id=1000000
    for key,g in data.groupby(['probe','state','dataset','tag','conc'],sort=True):
        if g.n_evaluated.nunique()!=1:raise ValueError('N empirico cambia entre scores')
        if g.threshold.duplicated().any():raise ValueError('Scores empiricos duplicados')
        if not g.threshold.is_monotonic_decreasing:raise ValueError('Scores empiricos fuera de orden')
        meta=dict(zip(['probe','state','dataset','tag','conc'],key));meta['conc']=int(meta['conc'])
        meta.update(n=int(g.n_evaluated.iloc[0]),positive=int((g.tp+g.fn).iloc[0]),negative=int((g.fp+g.tn).iloc[0]),base_id=base_id,
                    points=[[None if np.isinf(r.threshold) else float(r.threshold),int(r.tp),int(r.fp)] for r in g.itertuples()])
        groups.append(meta);base_id+=len(g)
    data.rename(columns={'n_evaluated':'N','tp':'TP','fp':'FP','tn':'TN','fn':'FN','recall':'TPR','fpr':'FPR'}).to_csv(Path(out)/'roc_empirical_point_counts.csv',index=False)
    return groups


def top_fraction(curve, fraction):
    if not 0<fraction<=1:raise ValueError('La fraccion debe estar en (0,1]')
    n=int(curve.n_selected.iloc[-1]);k=max(1,int(np.ceil(n*fraction)))
    return curve[curve.n_selected.ge(k)].iloc[0]


def confidence_bootstrap(frame, boot, rng):
    """Remuestrea casos enteros y vuelve a elegir el top10 en cada replica."""
    ordered=frame.sort_values('confidence_score',ascending=False,kind='stable')
    cases,unique=pd.factorize(ordered.case_id)
    if len(unique)<2:return dict(bootstrap_valid_auc=0)
    scores=ordered.confidence_score.to_numpy();y=ordered.correct.to_numpy(float)
    starts=np.r_[0,np.flatnonzero(scores[:-1]!=scores[1:])+1]
    result={k:[] for k in ['baseline','top10_precision','gain_pp','roc_auc']}
    for offset in range(0,boot,100):
        b=min(100,boot-offset)
        case_weights=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=b)
        w=case_weights[:,cases]
        positive=np.add.reduceat(w*y,starts,axis=1)
        negative=np.add.reduceat(w*(1-y),starts,axis=1)
        cp=positive.cumsum(axis=1);cn=negative.cumsum(axis=1);total=cp[:,-1]+cn[:,-1]
        baseline=cp[:,-1]/total
        selected=cp+cn;ix=(selected>=np.ceil(.1*total)[:,None]).argmax(axis=1);row=np.arange(b)
        precision=cp[row,ix]/selected[row,ix]
        denominator=cp[:,-1]*cn[:,-1]
        area=np.divide((positive*(cn-.5*negative)).sum(axis=1),denominator,
                       out=np.full(b,np.nan),where=denominator>0)
        # area anterior es P(score positivo menor que negativo); invertir.
        result['baseline'].extend(baseline);result['top10_precision'].extend(precision)
        result['gain_pp'].extend(100*(precision-baseline));result['roc_auc'].extend(1-area)
    answer={}
    for name,values in result.items():
        finite=np.asarray(values)[np.isfinite(values)]
        lo,hi=np.quantile(finite,[.025,.975]) if len(finite) else (np.nan,np.nan)
        answer[name+'_ci_low']=lo;answer[name+'_ci_high']=hi
    answer['bootstrap_valid_auc']=int(np.isfinite(result['roc_auc']).sum())
    return answer


def fixed_score_thresholds(start=.90,step=.05):
    """Cortes absolutos de confidence_score, sin cuantiles de predicciones."""
    if not np.isfinite(start) or not 0<start<=1 or step not in (.05,.10):
        raise ValueError('Inicio en (0,1] y paso 0.05 o 0.10')
    thresholds=np.round(start-step*np.arange(int(np.floor(start/step+1e-9))+1),10)
    if thresholds[-1]>0:thresholds=np.r_[thresholds,0.]
    return thresholds


def fixed_score_curve(labels,scores,start=.90,step=.05):
    """Evalua siempre el mismo N; solo varia la clasificacion score >= corte."""
    y=np.asarray(labels,bool);s=np.asarray(scores,float)
    if len(y)!=len(s) or not len(y) or not np.isfinite(s).all() or np.any((s<0)|(s>1)):
        raise ValueError('Se requieren scores finitos entre 0 y 1 y etiquetas del mismo largo no vacio')
    thresholds=np.r_[np.inf,fixed_score_thresholds(start,step)]
    passed=s[:,None]>=thresholds[None,:]
    tp=(passed&y[:,None]).sum(axis=0);fp=(passed&~y[:,None]).sum(axis=0)
    p=int(y.sum());n=len(y)-p
    def divide(a,b):
        return np.divide(a,b,out=np.full(len(thresholds),np.nan),where=np.asarray(b)>0)
    return pd.DataFrame(dict(step=step,threshold=thresholds,
        point_kind=['roc_origin']+['score_threshold']*(len(thresholds)-1),
        n_evaluated=len(y),n_positive_truth=p,n_negative_truth=n,
        n_classified_positive=tp+fp,n_classified_negative=len(y)-tp-fp,
        tp=tp,fp=fp,tn=n-fp,fn=p-tp,
        precision=divide(tp,tp+fp),recall=divide(tp,p),fpr=divide(fp,n),
        specificity=divide(n-fp,n),accuracy=(tp+n-fp)/len(y)))


def grid_auc(curve):
    """Area trapezoidal aproximada de la rejilla, incluido el origen tecnico."""
    x=curve.fpr.to_numpy();y=curve.recall.to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(y).all():return np.nan
    return float(np.sum(np.diff(x)*(y[1:]+y[:-1])/2))


def fixed_score_bootstrap(frame,curve,boot,rng):
    """IC por casos para cada corte fijo; nunca calcula un top de predicciones."""
    case_ids,cases=pd.factorize(frame.case_id);k=len(cases);t=curve.threshold.to_numpy()
    if k<2:return {},{}
    y=frame.correct.to_numpy(bool);s=frame.confidence_score.to_numpy()
    passed=s[:,None]>=t[None,:]
    tp_case=np.zeros((k,len(t)),float);fp_case=np.zeros_like(tp_case)
    np.add.at(tp_case,case_ids,passed&y[:,None]);np.add.at(fp_case,case_ids,passed&~y[:,None])
    pos_case=np.bincount(case_ids,weights=y,minlength=k);neg_case=np.bincount(case_ids,weights=~y,minlength=k)
    values={name:[] for name in ['precision','recall','fpr','accuracy']};aucs=[]
    for offset in range(0,boot,100):
        size=min(100,boot-offset);weights=rng.multinomial(k,np.full(k,1/k),size=size)
        tp=weights@tp_case;fp=weights@fp_case
        p=(weights@pos_case)[:,None];n=(weights@neg_case)[:,None]
        def divide(a,b):return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
        recall=divide(tp,p);fpr=divide(fp,n)
        values['precision'].append(divide(tp,tp+fp));values['recall'].append(recall)
        values['fpr'].append(fpr);values['accuracy'].append(divide(tp+n-fp,p+n))
        aucs.extend(np.sum(np.diff(fpr,axis=1)*(recall[:,1:]+recall[:,:-1])/2,axis=1))
    intervals={}
    for name,parts in values.items():
        a=np.concatenate(parts)
        for suffix,q in [('ci_low',.025),('ci_high',.975)]:
            intervals[name+'_'+suffix]=[float(np.quantile(v[np.isfinite(v)],q)) if np.isfinite(v).any() else np.nan for v in a.T]
    finite=np.asarray(aucs)[np.isfinite(aucs)]
    summary=dict(auc_bootstrap_valid=len(finite),
                 roc_auc_grid_ci_low=float(np.quantile(finite,.025)) if len(finite) else np.nan,
                 roc_auc_grid_ci_high=float(np.quantile(finite,.975)) if len(finite) else np.nan)
    return intervals,summary


def plot_interaction_confidence(probe,curves,summaries,folder,kinds=('roc','precision_score','precision_recall'),empirical_curves=None):
    """Curvas por cortes absolutos y N fijo; ROC separadas para pasos 0.05/0.10."""
    if empirical_curves is None:empirical_curves=pd.read_csv(folder/'empirical_curves.csv')
    full=empirical_curves[empirical_curves.scope.eq('all_models')&empirical_curves.chemistry.eq('all_valid')]
    chosen=curves[curves.scope.eq('all_models')&curves.chemistry.eq('all_valid')]
    stats=summaries[summaries.scope.eq('all_models')&summaries.chemistry.eq('all_valid')]
    datasets=sorted(chosen.dataset.unique());copies=sorted(chosen.conc.unique())
    colors={'apo':'#c65829','holo':'#216bb1'}
    for step in sorted(chosen.step.unique()):
        selected=chosen[chosen.step.eq(step)];suffix=f'{int(round(step*100)):02d}'
        for kind in kinds:
            fig,axes=plt.subplots(len(datasets),len(copies),figsize=(5*len(copies),4.2*len(datasets)),squeeze=False)
            for i,dataset in enumerate(datasets):
                for j,conc in enumerate(copies):
                    ax=axes[i,j]
                    for (state,tag),g in selected[selected.dataset.eq(dataset)&selected.conc.eq(conc)].groupby(['state','tag']):
                        row=stats[stats.step.eq(step)&stats.state.eq(state)&stats.tag.eq(tag)&stats.dataset.eq(dataset)&stats.conc.eq(conc)].iloc[0]
                        name=state.capitalize()+(f' {tag}' if selected.tag.nunique()>1 else '')
                        color=colors[state];actual=g[g.point_kind.eq('score_threshold')]
                        if kind=='roc':
                            if pd.isna(row.roc_auc):continue
                            empirical=full[full.state.eq(state)&full.tag.eq(tag)&full.dataset.eq(dataset)&full.conc.eq(conc)]
                            ax.plot(empirical.fpr,empirical.recall,color=color,linewidth=1.8,label=f'{name}: AUC={row.roc_auc:.3f}; N={int(row.n_predictions)}')
                            points=actual.drop_duplicates(['fpr','recall'])
                            ax.scatter(points.fpr,points.recall,s=22,color=color,zorder=3)
                            last_labeled=None
                            for _,point in points.iterrows():
                                position=np.array([point.fpr,point.recall])
                                if last_labeled is not None and (np.linalg.norm(position-last_labeled)<.13 or (point.fpr>.94 and point.recall>.94)):
                                    continue
                                offset=(-24,-12 if state=='holo' else -25) if point.recall>.92 else (4,7 if state=='holo' else -12)
                                ax.annotate(f'{point.threshold:.2f}',(point.fpr,point.recall),xytext=offset,textcoords='offset points',fontsize=7,color=color)
                                last_labeled=position
                        elif kind=='precision_score':
                            ax.plot(actual.threshold,100*actual.precision,'o-',color=color,label=f'{name}; N={int(row.n_predictions)}')
                            ax.axhline(100*row.baseline_precision,color=color,linestyle=':',alpha=.6)
                        else:
                            if row.n_correct==0:continue
                            empirical=full[full.state.eq(state)&full.tag.eq(tag)&full.dataset.eq(dataset)&full.conc.eq(conc)]
                            ax.step(empirical.recall,empirical.precision,where='pre',color=color,label=f'{name}; N={int(row.n_predictions)}')
                            ax.scatter(actual.recall,actual.precision,color=color,s=20)
                    label=f'{conc} copia'+('s' if conc!=1 else '')
                    if dataset!='all_predictions':label=f'{dataset.replace("boltz_out_", "")} · '+label
                    ax.set_title(label);ax.grid(alpha=.2)
                    if kind=='roc':
                        ax.plot([0,1],[0,1],'--',color='gray',linewidth=1)
                        ax.set(xlabel='FPR = FP / (FP + TN)',ylabel='TPR = TP / (TP + FN)',xlim=(-.02,1.02),ylim=(-.02,1.02))
                    elif kind=='precision_score':ax.set(xlabel='Umbral absoluto de confidence_score',ylabel='Precision (%)',xlim=(selected.threshold.replace(np.inf,np.nan).max(),0),ylim=(0,100))
                    else:ax.set(xlabel='Recall',ylabel='Precision',xlim=(0,1),ylim=(0,1))
                    handles,_=ax.get_legend_handles_labels()
                    if handles:ax.legend(fontsize=7,loc='lower right' if kind=='roc' else 'best')
                    else:ax.text(.5,.5,'Sin datos suficientes',ha='center',transform=ax.transAxes)
            start=selected.threshold.replace(np.inf,np.nan).max()
            title='ROC empirica completa' if kind=='roc' else 'Precision-recall completa' if kind=='precision_recall' else 'Precision en los cortes marcados'
            fig.suptitle(f'{probe} · {title}\nN fijo; marcas desde score {start:.2f} hasta 0.00, cada {step:.2f}')
            footer='Linea: todos los scores distintos, sin suavizado. Marcas: cortes consultables.' if kind!='precision_score' else 'Cada punto representa un corte absoluto de score; N fijo.'
            fig.text(.5,.005,footer+' Correcta = al menos una interaccion coincidente.',ha='center',fontsize=8)
            fig.tight_layout(rect=(0,.025,1,.93))
            for extension in ['png','pdf']:fig.savefig(folder/f'{kind}_step_{suffix}.{extension}',dpi=170,bbox_inches='tight')
            plt.close(fig)


def combine_prediction_batches(data):
    """Unifica lotes computacionales sin dar peso doble a la misma prediccion."""
    key=['case_id','probe','conc','state','tag','model']
    if data[key+['dataset']].isna().any().any():raise ValueError('Identificadores ausentes al unir lotes')
    duplicated=data.duplicated(key,keep=False)
    if duplicated.any():
        example=data.loc[duplicated,key+['dataset']].head(4).to_dict('records')
        raise ValueError(f'Predicciones repetidas entre lotes; no se cuentan dos veces: {example}')
    merged=data.copy()
    merged['dataset_origin']=merged['dataset']
    merged['dataset']='all_predictions'
    return merged


def run_interaction_confidence(input_dir,out,boot,start=.90,steps=(.05,.10)):
    """Evaluacion de umbrales absolutos manteniendo N y verdad constantes."""
    import hashlib
    for step in steps:fixed_score_thresholds(start,step)
    input_dir=Path(input_dir).resolve();out=Path(out).resolve()
    if input_dir==out:raise ValueError('Usar una salida diferente del pipeline')
    out.mkdir(parents=True,exist_ok=True)
    paths={name:input_dir/f'{name}.csv' for name in ['crystal_comparison','models','crystal_references']}
    comparison=pd.read_csv(paths['crystal_comparison'],low_memory=False)
    models=pd.read_csv(paths['models'],usecols=['group_id','state','model','confidence_score'],low_memory=False)
    refs=pd.read_csv(paths['crystal_references'],usecols=['group_id','chem_source'],low_memory=False)
    keys=['group_id','state','model']
    data=comparison.merge(models,on=keys,how='left',validate='one_to_one',indicator=True)
    if not data._merge.eq('both').all():raise ValueError('Predicciones sin confidence score asociado')
    data=data.drop(columns='_merge').merge(refs,on='group_id',how='left',validate='many_to_one')
    data=combine_prediction_batches(data)
    data['correct']=data.n_matched.ge(1).where(data.status.eq('ok')).astype('boolean')
    data['eligible']=data.status.eq('ok')&np.isfinite(data.confidence_score)
    data['exclusion_reason']=np.where(data.status.ne('ok'),data.status,np.where(np.isfinite(data.confidence_score),'included','missing_confidence_score'))
    data.to_csv(out/'predictions_labeled.csv',index=False)
    data.groupby(['dataset_origin','probe','state','tag','conc','exclusion_reason'],dropna=False).size().rename('n_predictions').reset_index().to_csv(out/'batch_coverage.csv',index=False)
    strata=['probe','state','dataset','tag','conc']
    data.groupby(strata+['exclusion_reason'],dropna=False).size().rename('n_predictions').reset_index().to_csv(out/'coverage.csv',index=False)
    eligible=data[data.eligible].copy();eligible['correct']=eligible.correct.astype(bool)
    curves=[];summaries=[];empirical_curves=[];rng=np.random.default_rng(20261105)
    for chemistry in ['all_valid','ccd_only']:
        chemically=eligible if chemistry=='all_valid' else eligible[eligible.chem_source.eq('ccd_smiles')]
        for scope in ['all_models','model0']:
            subset=chemically if scope=='all_models' else chemically[chemically.model.eq(0)]
            for values,g in subset.groupby(strata,sort=True):
                base=dict(zip(strata,values));base.update(scope=scope,chemistry=chemistry)
                empirical=empirical_score_curve(g.correct,g.confidence_score)
                for name,value in base.items():empirical[name]=value
                empirical_curves.append(empirical)
                bootstrap_empirical=confidence_bootstrap(g,boot,rng)
                empirical_ci={name:value for name,value in bootstrap_empirical.items() if name.startswith('roc_auc_') or name=='bootstrap_valid_auc'}
                for step in steps:
                    curve=fixed_score_curve(g.correct,g.confidence_score,start,step)
                    ci,auc_ci=fixed_score_bootstrap(g,curve,boot,rng)
                    for name,value in ci.items():curve[name]=value
                    row=dict(base,step=step,score_start=start,n_predictions=len(g),n_cases=g.case_id.nunique(),
                             source_batches=';'.join(sorted(g.dataset_origin.unique())),n_source_batches=g.dataset_origin.nunique(),
                             n_correct=int(g.correct.sum()),n_incorrect=int((~g.correct).sum()),baseline_precision=g.correct.mean(),
                             n_zero_reference=int(g.n_reference.eq(0).sum()),roc_auc_grid=grid_auc(curve),
                             roc_auc=auc(g.correct,g.confidence_score),
                             roc_auc_empirical_reference=auc(g.correct,g.confidence_score),**empirical_ci,
                             roc_status='ok' if g.correct.nunique()==2 else 'single_class',**auc_ci)
                    first=curve[curve.threshold.eq(start)].iloc[0]
                    row.update(tp_at_start=int(first.tp),fp_at_start=int(first.fp),tn_at_start=int(first.tn),fn_at_start=int(first.fn),
                               precision_at_start=first.precision,tpr_at_start=first.recall,fpr_at_start=first.fpr)
                    summaries.append(row)
                    for name,value in base.items():curve[name]=value
                    curves.append(curve)
            print(f'Umbrales absolutos: {chemistry}, {scope}',flush=True)
    curves=pd.concat(curves,ignore_index=True);summary=pd.DataFrame(summaries)
    empirical_curves=pd.concat(empirical_curves,ignore_index=True)
    empirical_curves.to_csv(out/'empirical_curves.csv',index=False)
    curves.to_csv(out/'threshold_curves.csv',index=False)
    curves[curves.point_kind.eq('score_threshold')].to_csv(out/'score_thresholds.csv',index=False)
    summary.to_csv(out/'summary.csv',index=False)
    summary[summary.scope.eq('all_models')&summary.chemistry.eq('all_valid')].to_csv(out/'roc_summary.csv',index=False)
    sections=[]
    for probe in sorted(eligible.probe.unique()):
        folder=out/'by_probe'/probe;folder.mkdir(parents=True,exist_ok=True)
        cc=curves[curves.probe.eq(probe)];ss=summary[summary.probe.eq(probe)]
        cc.to_csv(folder/'threshold_curves.csv',index=False);ss.to_csv(folder/'summary.csv',index=False)
        ec=empirical_curves[empirical_curves.probe.eq(probe)]
        ec.to_csv(folder/'empirical_curves.csv',index=False)
        plot_interaction_confidence(probe,cc,ss,folder,empirical_curves=ec)
        table=ss[ss.scope.eq('all_models')&ss.chemistry.eq('all_valid')][['state','dataset','tag','conc','step','n_predictions','tp_at_start','fp_at_start','tn_at_start','fn_at_start','roc_auc']]
        sections.append(f'<section id="{probe}"><h2>{probe}</h2>'+table.to_html(index=False,float_format=lambda x:f'{x:.3f}')+''.join(f'<h3>Paso de score {step:.2f}</h3><img src="by_probe/{probe}/roc_step_{int(round(step*100)):02d}.png" alt="ROC {probe} paso {step:.2f}">' for step in steps)+'</section>')
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),bootstrap=boot,seed=20261105,
                  analysis='empirical_roc_with_fixed_score_markers',score_start=start,score_steps=list(steps),
                  threshold_grids={f'{step:.2f}':fixed_score_thresholds(start,step).tolist() for step in steps},
                  positive='status=ok and n_matched>=1',unit='prediction_model_any_copy',strata=strata,
                  merged_computational_batches=True,source_batches=sorted(data.dataset_origin.unique()),duplicate_policy='error_on_repeated_case_probe_copies_state_tag_model',
                  fixed_n_per_condition=True,decision='confidence_score >= threshold',origin='score=+inf, no predicted positives',
                  auc='exact empirical ROC AUC across all distinct confidence scores; fixed-grid area retained only as secondary diagnostic',
                  inputs={name:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for name,p in paths.items()},
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  n_input=len(data),n_eligible=len(eligible),n_correct=int(eligible.correct.sum()),n_summary_strata=len(summary))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    notes=f'''# ROC empirica completa con cortes de score marcados

La curva recorre TODOS los scores distintos de confidence_score. Se mantienen
las mismas {len(eligible):,} predicciones validas, sin seleccionar un top porcentual.
Cada condicion conserva N y sus etiquetas correctas/incorrectas en todos los puntos.
Set1 y set2 son particiones computacionales del mismo conjunto: se unen las
predicciones individuales antes de calcular curvas y AUC, sin promediar curvas.
No hay predicciones repetidas por caso, sonda, copias, estado, tag y modelo.
`dataset_origin` conserva el lote de cada entrada y `batch_coverage.csv` su cobertura.
Correcta = al menos una interaccion coincidente con el ligando del cristal.
Positiva predicha = confidence_score >= umbral. TP+FP+TN+FN=N en cada corte.

La linea y el AUC se calculan con todos los scores observados, incluidos los
mayores que {start:.2f}. No se aplica suavizado ni se inventan puntos. Se incluye
el origen con score infinito, donde TP=FP=0, TN=negativos y FN=positivos.
Los scores empatados entran juntos. Con una sola clase la ROC/AUC queda NA.

Sobre esa misma curva se marcan cortes desde {start:.2f} hasta 0.00, cada
{', '.join(f'{step:.2f}' for step in steps)}. Cambiar el paso SOLO cambia las
marcas y su tabla; la curva completa, N y el AUC permanecen iguales.
Si varios cortes dan los mismos conteos, sus marcas se superponen y la tabla
conserva cada corte por separado.

Principal: all_models/all_valid. Se mantienen sensibilidades model0 y ccd_only.
Se excluyen las comparaciones invalidas. Las referencias validas sin interacciones
permanecen negativas bajo la definicion solicitada. Los IC del 95% usan {boot}
replicas bootstrap de casos completos. Es una evaluacion descriptiva, no validacion
de umbrales en casos independientes. La quimica inferida del PDB sigue identificada.

Archivos:
- dashboard_roc.html: HTML autocontenido con ROC completas y visor de conteos.
  La tabla permite elegir cortes marcados o todos los scores distintos.
- empirical_curves.csv: todos los scores, conteos, TPR/FPR y N por condicion,
  tanto principal como sensibilidades; sin duplicar por paso de marcas.
- roc_empirical_point_counts.csv: todos los puntos principales con TP/FP/TN/FN.
- roc_point_counts.csv: cortes marcados y origen tecnico por paso.
- threshold_curves.csv / score_thresholds.csv: cortes marcados con conteos e IC.
- summary.csv / roc_summary.csv: AUC empirico (`roc_auc`) e IC; el area de rejilla
  `roc_auc_grid` se conserva solo como diagnostico secundario y no se dibuja.
- predictions_labeled.csv / coverage.csv: observaciones y exclusiones.
- by_probe/: tablas y figuras completas con marcas para ambos pasos.

Reproducir: python3 scripts/08_confidence_audit.py --interaction-input {input_dir} --out {out} --score-start {start} --score-steps {' '.join(map(str,steps))} --bootstrap {boot}
'''
    (out/'informe.md').write_text(notes)
    intro=f'<h1>ROC empirica completa · confidence score</h1><p>N fijo por condicion. Linea y AUC: todos los scores distintos. Marcas desde {start:.2f}; pasos '+', '.join(f'{step:.2f}' for step in steps)+'. El selector de paso cambia las marcas; la curva completa es la misma.</p><p><a href="dashboard_roc.html">Dashboard ROC para compartir</a> · <a href="informe.md">Metodologia</a> · <a href="roc_point_counts.csv">TP/FP/TN/FN por punto</a></p>'
    (out/'index.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><title>ROC · score fijo</title><style>body{max-width:1450px;margin:30px auto;font:15px/1.5 Arial;padding:0 20px}img{width:100%;height:auto}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:5px}section{margin:40px 0}</style>'+intro+''.join(sections)+'</html>')
    export_roc_dashboard(out)
    print(f'Reconstruccion completa: {out}/index.html',flush=True)


def dashboard_point_data(out):
    """Datos primarios de cada punto ROC, incluido el origen tecnico."""
    data=pd.read_csv(Path(out)/'threshold_curves.csv')
    data=data[data.scope.eq('all_models')&data.chemistry.eq('all_valid')].copy()
    columns=['probe','state','dataset','tag','conc','step','threshold','point_kind',
             'n_evaluated','tp','fp','tn','fn','recall','fpr']
    data=data[columns].reset_index(drop=True)
    if data.empty:raise ValueError('No hay puntos ROC principales para el dashboard')
    counts=data[['n_evaluated','tp','fp','tn','fn']].to_numpy(float)
    if not np.isfinite(counts).all() or np.any(counts<0) or np.any(counts!=np.floor(counts)):
        raise ValueError('Los conteos deben ser enteros finitos no negativos')
    if not data[['tp','fp','tn','fn']].sum(axis=1).eq(data.n_evaluated).all():
        raise ValueError('Conteos de confusion inconsistentes con N')
    key=['probe','state','dataset','tag','conc','step']
    if not data.groupby(key).n_evaluated.nunique().eq(1).all():raise ValueError('N cambia entre umbrales')
    if data.duplicated(key+['threshold']).any():raise ValueError('Puntos ROC duplicados')
    data['_id']=range(len(data))
    return data


def export_roc_dashboard(out):
    """HTML autocontenido con selector de sonda y paso absoluto de score."""
    import base64
    import hashlib
    import html
    out=Path(out).resolve()
    points=dashboard_point_data(out)
    empirical_groups=dashboard_empirical_data(out)
    empirical_json=json.dumps(empirical_groups,allow_nan=False,separators=(',',':')).replace('<',chr(92)+'u003c')
    counts_columns=['probe','state','dataset','tag','conc','step','threshold','point_kind','n_evaluated','tp','fp','tn','fn','recall','fpr']
    points[counts_columns].rename(columns={'n_evaluated':'N','tp':'TP','fp':'FP','tn':'TN','fn':'FN','recall':'TPR','fpr':'FPR'}).to_csv(out/'roc_point_counts.csv',index=False)
    points_json=points.to_json(orient='records',double_precision=15).replace('<',chr(92)+'u003c')
    files=sorted((out/'by_probe').glob('*/roc_step_*.png'))
    if not files:raise ValueError(f'No hay ROC de umbrales absolutos en {out}/by_probe/')
    by_probe={}
    for path in files:by_probe.setdefault(path.parent.name,[]).append(path)
    labels={'acetamide':'Acetamida','acetate':'Acetato','acetonitrile':'Acetonitrilo',
            'benzene':'Benceno','ethanol':'Etanol','isopropanol':'Isopropanol',
            'methylammonium':'Metilamonio','phenol':'Fenol'}
    inspector_markup='<div class="point-inspector">\n<div class="counts-heading"><h3>Conteos en cada punto</h3><a class="counts-download download" download>Descargar conteos CSV ↗</a></div>\n<p class="counts-help">Los lotes set1 y set2 están unidos. Elegí copias y estado y pasá el cursor, enfocá o seleccioná un punto o una fila. Todos los umbrales conservan el mismo N.</p>\n<div class="counts-filters">\n<label class="point-dataset-label">Conjunto<select class="point-dataset"></select></label>\n<label>Copias<select class="point-copies"></select></label>\n<label>Estado<select class="point-state"></select></label>\n<label class="point-tag-label">Tag<select class="point-tag"></select></label>\n<label>Tabla<select class="point-mode"><option value="marks">Cortes marcados</option><option value="all">Todos los scores</option></select></label>\n</div>\n<div class="point-summary" aria-live="polite"></div>\n<div class="confusion-cards"></div>\n<div class="point-detail-grid"><div class="point-plot"></div>\n<div class="counts-scroll"><table class="counts-table"><caption>Conteos por umbral de confidence score</caption><thead><tr><th scope="col">Umbral ≥</th><th scope="col">N</th><th scope="col">TP</th><th scope="col">FP</th><th scope="col">TN</th><th scope="col">FN</th><th scope="col">TPR</th><th scope="col">FPR</th></tr></thead><tbody class="counts-body"></tbody></table></div></div>\n<p class="counts-help">∞ identifica el origen técnico de la ROC: ninguna predicción supera ese corte. Varios umbrales pueden dar el mismo punto y los mismos conteos.</p>\n</div>\n'
    buttons=[];panels=[];sources=[];available_steps=sorted({p.stem.rsplit('_',1)[1] for p in files})
    for index,(probe,paths) in enumerate(sorted(by_probe.items())):
        title=labels.get(probe,probe);images=[];first_encoded=None
        buttons.append(f'<button class="probe-button" data-probe="{html.escape(probe)}" type="button" aria-pressed="false"><span>{html.escape(title)}</span><span class="probe-code">{html.escape(probe)}</span></button>')
        for path in sorted(paths):
            step=path.stem.rsplit('_',1)[1];content=path.read_bytes();encoded=base64.b64encode(content).decode('ascii')
            if first_encoded is None:first_encoded=encoded
            sources.append(dict(probe=probe,step=step,sha256=hashlib.sha256(content).hexdigest()))
            images.append(f'<img class="roc-figure" data-step="{step}" src="data:image/png;base64,{encoded}" alt="ROC empirica completa de {html.escape(title)}; cortes marcados cada {int(step)/100:.2f}; N fijo por condicion." decoding="async">')
        panels.append(f'''<section class="roc-panel" id="{html.escape(probe)}" aria-labelledby="title-{html.escape(probe)}">
<div class="panel-heading"><div><p class="eyebrow">SONDA {index+1:02d} / {len(by_probe):02d}</p><h2 id="title-{html.escape(probe)}">{html.escape(title)}</h2></div><a class="download" download="ROC_{html.escape(probe)}.png" href="data:image/png;base64,{first_encoded}">Descargar PNG <span aria-hidden="true">↗</span></a></div>
{''.join(images)}{inspector_markup}</section>''')
    step_options=''.join(f'<option value="{step}">{int(step)/100:.2f}</option>' for step in available_steps)
    document=r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Curvas ROC · Sondas moleculares</title>
<style>
:root{color-scheme:light;--ink:#142b3c;--muted:#627381;--line:#dce4e9;--blue:#216bb1;--orange:#c65829;--paper:#fff;--bg:#f3f6f8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}button,a{-webkit-tap-highlight-color:transparent}button{font:inherit;cursor:pointer}a{color:inherit}button:focus-visible,a:focus-visible,summary:focus-visible{outline:3px solid #64a7dc;outline-offset:4px}
header{background:#132c3f;color:white;padding:30px 38px 25px;border-bottom:4px solid #80bbd3}.header-inner{max-width:1750px;margin:auto}.eyebrow{font-size:10px;letter-spacing:.18em;font-weight:750;margin:0 0 7px;color:var(--muted)}header .eyebrow{color:#a9c9d9}h1{font-size:clamp(24px,3vw,34px);font-weight:650;letter-spacing:-.04em;line-height:1.15;margin:0 0 10px}header p{margin:0;color:#cfdee7;font-size:13px;max-width:1000px}.header-line{display:flex;align-items:center;justify-content:space-between;gap:25px}.offline{font-size:11px;letter-spacing:.04em;border:1px solid #466071;border-radius:99px;padding:7px 12px;white-space:nowrap;color:#d6e9f3}
.layout{display:grid;grid-template-columns:218px minmax(0,1fr);gap:25px;max-width:1826px;margin:auto;padding:28px 38px}aside{align-self:start;position:sticky;top:24px}.nav-title{font-size:10px;letter-spacing:.16em;color:var(--muted);margin:0 0 12px;font-weight:750}.probe-list{display:flex;flex-direction:column;gap:5px}.probe-button{display:flex;flex-direction:column;align-items:flex-start;border:1px solid transparent;background:transparent;padding:10px 12px;border-radius:9px;color:var(--ink);text-align:left;font-size:14px;font-weight:600}.probe-button:hover{background:#e6edf2}.probe-button[aria-pressed=true]{background:white;border-color:#bdced9;box-shadow:0 2px 6px #17304808}.probe-button[aria-pressed=true]>span:first-child{color:var(--blue)}.probe-code{font-size:10px;font-weight:400;color:var(--muted);line-height:1.4}.side-note{font-size:11px;color:var(--muted);padding-top:18px;margin-top:20px;border-top:1px solid var(--line)}main{min-width:0}.toolbar{display:flex;align-items:center;justify-content:space-between;gap:18px;margin:0 0 16px}.legend{display:flex;gap:18px;align-items:center;flex-wrap:wrap;font-size:12px;color:var(--muted)}.legend span{display:flex;align-items:center;gap:7px}.swatch{height:3px;width:23px;background:var(--orange);display:inline-block}.swatch.holo{background:var(--blue)}.swatch.random{background:transparent;border-top:2px dashed #8b969e}.actions{display:flex;gap:8px}.action{border:1px solid #ccd8df;background:white;border-radius:7px;padding:7px 11px;font-size:12px;color:var(--ink);white-space:nowrap}.action:hover{background:#e9f0f4}.roc-panel{background:white;border:1px solid var(--line);border-radius:13px;padding:20px 22px 12px;margin:0 0 22px;box-shadow:0 4px 20px #17304804;scroll-margin-top:18px}.panel-heading{display:flex;justify-content:space-between;align-items:center;gap:15px;border-bottom:1px solid #edf1f4;padding-bottom:13px;margin-bottom:10px}.panel-heading h2{font-size:22px;letter-spacing:-.03em;font-weight:650;margin:0}.panel-heading .eyebrow{font-size:9px;margin-bottom:3px}.download{font-size:11px;color:var(--blue);text-decoration:none;padding:7px 0;white-space:nowrap}.download:hover{text-decoration:underline}.roc-panel img{display:block;width:100%;height:auto}.js .roc-panel[hidden],.js .roc-figure[hidden]{display:none}details{font-size:12px;color:var(--muted);padding:0 2px 25px}summary{cursor:pointer;color:var(--ink);font-weight:550}details p{max-width:960px;margin-bottom:0}footer{font-size:11px;color:var(--muted);padding:0 0 22px}
@media(min-width:1800px){.layout{grid-template-columns:230px minmax(0,1fr)}}
@media(max-width:1000px){header{padding:25px}.layout{padding:22px;grid-template-columns:160px minmax(0,1fr);gap:16px}.toolbar{flex-direction:column;align-items:flex-start}.roc-panel{padding:15px 12px}.probe-button{font-size:13px}.offline{display:none}}
@media(max-width:700px){header{padding:24px 18px}.layout{display:block;padding:18px 12px}aside{position:static;margin-bottom:20px}.probe-list{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:5px}.probe-button{padding:8px 10px;background:#e9eff3}.probe-code,.side-note{display:none}.nav-title{margin-left:4px}.toolbar{gap:12px}.legend{font-size:11px;gap:12px}.panel-heading h2{font-size:20px}.roc-panel{padding:14px 5px}.panel-heading{padding:0 10px 12px}.download{font-size:10px}}
@media print{body{background:white}header{background:white!important;color:#142b3c;padding:10px 0;border-bottom:1px solid #ccd8df}header p{color:#627381}header .eyebrow,aside,.toolbar,.download,details,footer,.offline{display:none!important}.layout{display:block;padding:0}.roc-panel,.js .roc-panel[hidden]{display:block!important;border:0;border-radius:0;box-shadow:none;break-inside:avoid;break-after:page;padding:15px 0}.roc-panel:last-of-type{break-after:auto}.roc-panel img{width:100%}.panel-heading{margin:0;border:0}.panel-heading h2{font-size:20px}h1{font-size:24px}@page{size:A4 landscape;margin:10mm}}

.point-inspector{border-top:1px solid var(--line);margin-top:15px;padding:20px 8px 10px}.counts-heading{display:flex;justify-content:space-between;align-items:center;gap:15px}.counts-heading h3{font-size:17px;margin:0}.counts-help{font-size:12px;color:var(--muted);margin:8px 0 14px}.counts-filters{display:flex;gap:12px;flex-wrap:wrap;margin:14px 0}.counts-filters label{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)}.counts-filters select{font:13px system-ui;padding:7px 10px;min-width:100px;border:1px solid #ccd8df;border-radius:6px;background:white;color:var(--ink)}.counts-filters [hidden]{display:none}.point-summary{font-size:12px;margin:12px 0;font-weight:600}.confusion-cards{display:grid;grid-template-columns:repeat(4,1fr);gap:9px}.confusion-card{padding:11px 13px;border:1px solid #dce4e9;border-radius:8px;background:#f7fafc}.confusion-card span{font-size:11px;font-weight:700;color:var(--muted);display:block}.confusion-card strong{font-size:23px;display:block}.confusion-card small{font-size:10px;color:var(--muted)}.point-detail-grid{display:grid;grid-template-columns:minmax(230px,.8fr) minmax(0,1.5fr);gap:18px;margin-top:16px;align-items:start}.point-plot svg{display:block;width:100%;max-height:350px}.point-plot circle{cursor:pointer;stroke:white;stroke-width:1.5}.point-plot circle.chosen-point{stroke:#142b3c;stroke-width:3;r:7}.point-plot circle:focus{outline:none;stroke:#142b3c;stroke-width:3}.counts-scroll{overflow:auto;max-height:350px;border:1px solid #dce4e9;border-radius:7px}.counts-table{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap;font-variant-numeric:tabular-nums}.counts-table caption{text-align:left;padding:9px 11px;font-weight:600;background:#f3f6f8}.counts-table td,.counts-table th{padding:7px 9px;text-align:right;border-bottom:1px solid #e6edf2}.counts-table thead th{position:sticky;top:0;background:#eaf0f4;font-size:10px;z-index:1}.counts-table th:first-child{text-align:left}.counts-table button{border:0;background:transparent;color:#216bb1;padding:0;font:inherit;text-decoration:underline;text-underline-offset:3px}.counts-table tr:hover,.counts-table tr.chosen-point{background:#eaf4fc}.counts-table tr.chosen-point{box-shadow:inset 3px 0 #216bb1}
@media(max-width:800px){.point-detail-grid{grid-template-columns:1fr}.point-plot svg{max-height:300px}.confusion-card{padding:9px 7px}.confusion-card strong{font-size:20px}.confusion-card small{font-size:9px}}@media print{.point-inspector{break-before:page}.counts-scroll{max-height:none;overflow:visible}.point-detail-grid{grid-template-columns:1fr 1.7fr}.counts-filters{display:none}}
</style></head><body>
<header><div class="header-inner"><p class="eyebrow">INTERACCIONES · CONFIDENCE SCORE</p><div class="header-line"><h1>Curvas ROC por sonda</h1><span class="offline">HTML AUTOCONTENIDO · SIN CONEXIÓN</span></div><p>Set1 y set2 unidos como un único conjunto. ROC por sonda, copias y estado; N fijo. Los pasos 0,05 y 0,10 cambian solo las marcas desde 0,90.</p></div></header>
<div class="layout"><aside><p class="nav-title">SELECCIONAR SONDA</p><nav class="probe-list" aria-label="Sondas">__BUTTONS__</nav><p class="side-note">La diagonal representa discriminación aleatoria (AUC = 0,5). La línea recorre todos los scores distintos. El AUC usa la ROC completa; el selector cambia solo las marcas.</p></aside>
<main><div class="toolbar"><div class="legend" aria-label="Leyenda"><span><i class="swatch" aria-hidden="true"></i>Apo</span><span><i class="swatch holo" aria-hidden="true"></i>Holo</span><span><i class="swatch random" aria-hidden="true"></i>Aleatorio</span></div><div class="actions" style="flex-wrap:wrap"><label class="action">Paso de marcas <select id="score-step" aria-label="Paso de los cortes marcados en la ROC">__STEP_OPTIONS__</select></label><button id="all-toggle" class="action" type="button" aria-pressed="false">Ver todas las sondas</button><button id="print" class="action" type="button">Imprimir / PDF</button></div></div>
<p id="selection-status" role="status" aria-live="polite" style="position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)"></p>
__PANELS__
<details><summary>Cómo se construyeron estas curvas</summary><p>La línea ROC recorre todos los scores distintos, incluidos los mayores que 0,90, sin suavizado. El AUC se calcula con esa curva empírica completa. Los pasos 0,05 y 0,10 controlan únicamente los cortes destacados: 0,90 → 0,85 → 0,80… o 0,90 → 0,80 → 0,70… Cambiar el paso no cambia la línea, el AUC ni el N de la condición. En cada corte TP+FP+TN+FN=N. Positiva predicha significa confidence_score ≥ corte; correcta significa recuperar al menos una interacción del ligando del cristal. Los scores empatados entran juntos. El origen usa un corte infinito. En el visor se pueden consultar los cortes marcados o todos los scores de la curva; pasar el cursor por la línea también muestra el punto empírico más cercano. Se incluyen modelos 0–4 con comparación válida, también referencias con química inferida del PDB. Set1 y set2 son lotes computacionales del mismo conjunto y se unieron antes de calcular las curvas. Se mantienen separadas sonda, copias y estado; el lote original está conservado en las tablas de entrada.</p></details>
<footer>Archivo único para compartir. Todas las imágenes y los datos están incorporados; no requiere internet ni archivos adicionales.</footer></main></div>
<script type="application/json" id="roc-provenance">__SOURCES__</script>
<script type="application/json" id="roc-point-data">__POINTS__</script>
<script type="application/json" id="roc-empirical-data">__EMPIRICAL__</script>
<script>
'use strict';
const panels=Array.from(document.querySelectorAll('.roc-panel'));
const buttons=Array.from(document.querySelectorAll('.probe-button'));
const toggle=document.getElementById('all-toggle');
let active=panels[0].id;
let showAll=false;
const stepSelector=document.getElementById('score-step');
let activeStep=stepSelector.value;
function validProbe(probe){return panels.some(panel=>panel.id===probe);}
const rocPointData=JSON.parse(document.getElementById('roc-point-data').textContent);
const rocEmpiricalGroups=JSON.parse(document.getElementById('roc-empirical-data').textContent);
function empiricalRows(group){
 if(!group)return [];
 if(!group.expanded)group.expanded=group.points.map((point,index)=>({probe:group.probe,state:group.state,dataset:group.dataset,tag:group.tag,conc:group.conc,step:null,threshold:point[0],point_kind:point[0]===null?'roc_origin':'empirical_threshold',n_evaluated:group.n,tp:point[1],fp:point[2],tn:group.negative-point[2],fn:group.positive-point[1],recall:group.positive?point[1]/group.positive:null,fpr:group.negative?point[2]/group.negative:null,_id:group.base_id+index}));
 return group.expanded;
}
const integer=new Intl.NumberFormat('es-AR',{maximumFractionDigits:0});
const decimal=new Intl.NumberFormat('es-AR',{minimumFractionDigits:2,maximumFractionDigits:2});
const esc=value=>String(value).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const thresholdText=row=>row.point_kind==='roc_origin'?'∞ (origen)':row.point_kind==='empirical_threshold'?String(row.threshold).replace('.',','):decimal.format(row.threshold);
const rateText=value=>value===null?'NA':decimal.format(100*value)+' %';
const unique=values=>Array.from(new Set(values));
function options(node,values,format=String){
 const previous=node.value;
 node.innerHTML=values.map(value=>`<option value="${esc(value)}">${esc(format(value))}</option>`).join('');
 node.value=values.map(String).includes(previous)?previous:String(values[0]??'');
}
function inspectPoint(panel,id){
 const rows=panel._rocRows||[];const row=rows.concat(panel._rocMarks||[],panel._rocFull||[]).find(item=>item._id===Number(id));
 if(!row)return;
 panel._selectedPoint=row._id;panel._selectedRow=row;
 panel.querySelector('.point-summary').textContent=`Umbral ≥ ${thresholdText(row)} · N = ${integer.format(row.n_evaluated)} · TPR = ${rateText(row.recall)} · FPR = ${rateText(row.fpr)}`;
 panel.querySelector('.confusion-cards').innerHTML=[['TP','Verdaderos positivos',row.tp],['FP','Falsos positivos',row.fp],['TN','Verdaderos negativos',row.tn],['FN','Falsos negativos',row.fn]].map(([key,label,count])=>`<div class="confusion-card"><span>${key}</span><strong>${integer.format(count)}</strong><small>${label}</small></div>`).join('');
 const tableRow=rows.find(item=>item._id===row._id)||rows.find(item=>item.tp===row.tp&&item.fp===row.fp);
 for(const tr of panel.querySelectorAll('tr[data-point]'))tr.classList.toggle('chosen-point',tableRow&&Number(tr.dataset.point)===tableRow._id);
 for(const point of panel.querySelectorAll('circle[data-point-ids]')){const ids=point.dataset.pointIds.split(',').map(Number);point.classList.toggle('chosen-point',ids.includes(row._id)||(panel._rocMarks||[]).some(mark=>ids.includes(mark._id)&&mark.tp===row.tp&&mark.fp===row.fp));}
 const cursor=panel.querySelector('.current-point');
 if(cursor){const visible=row.fpr!==null&&row.recall!==null;cursor.style.display=visible?'':'none';if(visible){cursor.setAttribute('cx',44+276*row.fpr);cursor.setAttribute('cy',280-250*row.recall);}}

}
function renderPointChart(rows,state,fullRows,markedRows){
 const finite=fullRows.filter(row=>row.recall!==null&&row.fpr!==null);
 if(!finite.length)return '<p class="counts-help">ROC no definida: falta una de las clases. Los conteos se muestran en la tabla.</p>';
 const x=value=>44+value*276,y=value=>280-value*250;
 const color=state==='apo'?'#c65829':'#216bb1';
 const grouped=new Map();
 for(const row of markedRows.filter(item=>item.recall!==null&&item.fpr!==null)){const key=row.fpr.toFixed(12)+':'+row.recall.toFixed(12);if(!grouped.has(key))grouped.set(key,[]);grouped.get(key).push(row);}
 let grid='';
 for(const value of [0,.25,.5,.75,1])grid+=`<path d="M${x(value)},30 V280 M44,${y(value)} H320" stroke="#e4eaf0" fill="none"/><text x="${x(value)}" y="299" text-anchor="middle">${value}</text><text x="35" y="${y(value)+4}" text-anchor="end">${value}</text>`;
 const points=Array.from(grouped.values()).map(group=>{
  const row=group[0],ids=group.map(item=>item._id).join(',');
  const tip=`Umbral: ${group.map(thresholdText).join(' / ')}. N=${row.n_evaluated}. TP=${row.tp}, FP=${row.fp}, TN=${row.tn}, FN=${row.fn}.`;
  return `<circle cx="${x(row.fpr)}" cy="${y(row.recall)}" r="5" fill="${color}" tabindex="0" role="button" aria-label="${esc(tip)}" data-point-ids="${ids}"><title>${esc(tip)}</title></circle>`;
 }).join('');
 return `<svg viewBox="0 0 350 335" role="group" aria-label="ROC interactiva: enfocar o seleccionar un punto para ver sus conteos"><g font-family="system-ui,sans-serif" font-size="10" fill="#627381">${grid}<path d="M44,30 V280 H320" stroke="#8396a3" fill="none"/><path d="M44,280 L320,30" stroke="#8b969e" stroke-dasharray="5 4"/><polyline points="${finite.map(row=>x(row.fpr)+','+y(row.recall)).join(' ')}" stroke="${color}" stroke-width="2" fill="none"/>${points}<circle class="current-point" r="7" fill="none" stroke="#142b3c" stroke-width="2" style="pointer-events:none"/><text x="182" y="326" text-anchor="middle">FPR</text><text transform="translate(13 155) rotate(-90)" text-anchor="middle">TPR</text></g></svg>`;
}
function renderInspector(panel){
 let rows=rocPointData.filter(row=>row.probe===panel.id&&Math.round(row.step*100)===Number(activeStep));
 const dataset=panel.querySelector('.point-dataset'),copies=panel.querySelector('.point-copies'),state=panel.querySelector('.point-state'),tag=panel.querySelector('.point-tag');
 const datasets=unique(rows.map(row=>row.dataset)).sort();
 options(dataset,datasets,value=>value==='all_predictions'?'Conjunto completo':value.replace('boltz_out_',''));
 panel.querySelector('.point-dataset-label').hidden=datasets.length===1;
 rows=rows.filter(row=>row.dataset===dataset.value);
 options(copies,unique(rows.map(row=>row.conc)).sort((a,b)=>a-b));
 rows=rows.filter(row=>row.conc===Number(copies.value));
 options(state,unique(rows.map(row=>row.state)).sort(),value=>value==='apo'?'Apo':'Holo');
 rows=rows.filter(row=>row.state===state.value);
 const tags=unique(rows.map(row=>row.tag)).sort();options(tag,tags);panel.querySelector('.point-tag-label').hidden=tags.length===1;
 rows=rows.filter(row=>row.tag===tag.value);
 panel._rocMarks=rows;
 const group=rocEmpiricalGroups.find(item=>item.probe===panel.id&&item.dataset===dataset.value&&item.conc===Number(copies.value)&&item.state===state.value&&item.tag===tag.value);
 const fullRows=empiricalRows(group);panel._rocFull=fullRows;
 if(panel.querySelector('.point-mode').value==='all')rows=fullRows;
 panel._rocRows=rows;
 panel.querySelector('.counts-body').innerHTML=rows.map(row=>`<tr data-point="${row._id}"><th scope="row"><button type="button" data-point="${row._id}">${esc(thresholdText(row))}</button></th>${['n_evaluated','tp','fp','tn','fn'].map(key=>`<td>${integer.format(row[key])}</td>`).join('')}<td>${rateText(row.recall)}</td><td>${rateText(row.fpr)}</td></tr>`).join('');
 panel.querySelector('.point-plot').innerHTML=renderPointChart(rows,state.value,fullRows,panel._rocMarks);
 const csvHeader=['sonda','conjunto','copias','estado','tag','paso','umbral','N','TP','FP','TN','FN','TPR','FPR'];
 const csvRows=rows.map(row=>[row.probe,row.dataset,row.conc,row.state,row.tag,row.step??'',row.threshold===null?'inf':row.threshold,row.n_evaluated,row.tp,row.fp,row.tn,row.fn,row.recall??'',row.fpr??'']);
 const cell=value=>'"'+String(value).replace(/"/g,'""')+'"';
 const csv='\uFEFF'+[csvHeader,...csvRows].map(row=>row.map(cell).join(',')).join('\r\n');
 const download=panel.querySelector('.counts-download');download.href='data:text/csv;charset=utf-8,'+encodeURIComponent(csv);download.download=`conteos_${panel.id}_${dataset.value}_${copies.value}copias_${state.value}_${panel.querySelector('.point-mode').value==='all'?'scores_completos':'paso_'+activeStep}.csv`;
 const previous=panel._selectedRow;
 const chosen=rows.find(row=>row._id===panel._selectedPoint)||rows.find(row=>previous&&row.tp===previous.tp&&row.fp===previous.fp)||rows.find(row=>row.point_kind==='score_threshold')||rows[0];
 if(chosen)inspectPoint(panel,chosen._id);
}
for(const panel of panels){
 for(const input of panel.querySelectorAll('.counts-filters select'))input.addEventListener('change',()=>renderInspector(panel));
 panel.querySelector('.point-plot').addEventListener('pointermove',event=>{
  if(event.target.closest('[data-point-ids]'))return;
  const svg=panel.querySelector('.point-plot svg');if(!svg||!svg.getScreenCTM())return;
  const cursor=svg.createSVGPoint();cursor.x=event.clientX;cursor.y=event.clientY;
  const position=cursor.matrixTransform(svg.getScreenCTM().inverse());
  if(position.x<44||position.x>320||position.y<30||position.y>280)return;
  const fpr=(position.x-44)/276,tpr=(280-position.y)/250;let nearest=null,best=Infinity;
  for(const row of panel._rocFull||[]){if(row.fpr===null||row.recall===null)continue;const distance=(row.fpr-fpr)**2+(row.recall-tpr)**2;if(distance<best){best=distance;nearest=row;}}
  if(nearest&&nearest._id!==panel._selectedPoint)inspectPoint(panel,nearest._id);
 });
 const handle=e=>{const target=e.target.closest('[data-point],[data-point-ids]');if(!target||!panel.contains(target))return;const id=target.dataset.point??target.dataset.pointIds.split(',')[0];inspectPoint(panel,id);};
 for(const name of ['mouseover','focusin','click'])panel.querySelector('.point-inspector').addEventListener(name,handle);
 panel.querySelector('.point-inspector').addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){if(e.target.matches('circle[data-point-ids]')){e.preventDefault();handle(e);}}});
}

function render(){
 document.documentElement.classList.add('js');
 for(const panel of panels){
  panel.hidden=!showAll&&panel.id!==active;
  const figures=Array.from(panel.querySelectorAll('.roc-figure'));
  for(const figure of figures)figure.hidden=figure.dataset.step!==activeStep;
  const shown=figures.find(figure=>!figure.hidden);
  const download=panel.querySelector('.download');
  if(shown){download.href=shown.src;download.download='ROC_'+panel.id+'_paso_'+activeStep+'.png';}
  renderInspector(panel);
 }
 for(const button of buttons)button.setAttribute('aria-pressed',String(!showAll&&button.dataset.probe===active));
 toggle.textContent=showAll?'Ver una sonda':'Ver todas las sondas';
 toggle.setAttribute('aria-pressed',String(showAll));
 const current=panels.find(panel=>panel.id===active);
 document.getElementById('selection-status').textContent=showAll?'Mostrando todas las sondas':'Mostrando '+current.querySelector('h2').textContent;
}
function select(probe){
 if(!validProbe(probe))return;
 active=probe;showAll=false;render();
 try{history.replaceState(null,'','#'+active);}catch(_error){}
}
stepSelector.addEventListener('change',()=>{activeStep=stepSelector.value;render();});
for(const button of buttons)button.addEventListener('click',()=>select(button.dataset.probe));
toggle.addEventListener('click',()=>{showAll=!showAll;render();});
document.getElementById('print').addEventListener('click',()=>window.print());
window.addEventListener('hashchange',()=>{const probe=location.hash.slice(1);if(validProbe(probe)){active=probe;showAll=false;render();}});
if(validProbe(location.hash.slice(1)))active=location.hash.slice(1);
render();
</script></body></html>'''
    document=document.replace('__BUTTONS__',''.join(buttons)).replace('__PANELS__',''.join(panels)).replace('__SOURCES__',json.dumps(sources)).replace('__STEP_OPTIONS__',step_options).replace('__POINTS__',points_json).replace('__EMPIRICAL__',empirical_json)
    if points.tag.eq('rnp').all():
        document=document.replace('Los lotes set1 y set2 están unidos.','Conjunto RNP; se conservan los estados y copias disponibles.')
        document=document.replace('Set1 y set2 unidos como un único conjunto.','Conjunto RNP, analizado por separado.')
        document=document.replace('Set1 y set2 son lotes computacionales del mismo conjunto y se unieron antes de calcular las curvas.',
                                  'Las particiones de ejecución RNP se reúnen antes de calcular las curvas.')
        if not points.state.eq('apo').any():
            document=document.replace('<span><i class="swatch" aria-hidden="true"></i>Apo</span>','')
    dest=out/'dashboard_roc.html';dest.write_text(document)
    print(f'Dashboard ROC autocontenido: {dest} ({dest.stat().st_size/1024/1024:.2f} MiB)',flush=True)
    return dest


def boltz_confidence_values(payload):
    """Keep every numeric JSON leaf; retain chain indices and pair direction."""
    values = {}

    def visit(value, path):
        if isinstance(value, dict):
            for key, item in value.items():
                visit(item, path + [str(key)])
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values['.'.join(path)] = float(value)
        elif value is not None:
            raise ValueError(f'Campo de confianza no numerico inesperado: {path}')

    visit(payload, [])
    return values


def plot_boltz_auc_heatmap(summary, metrics, conc, destination, supplementary=False):
    """Identical axes and color scale for Apo/Holo, retaining AUC below chance."""
    from matplotlib.colors import TwoSlopeNorm
    probes = sorted(summary.probe.unique())
    height = max(5.4, 1.9 + .36 * len(metrics))
    states = sorted(summary.state.unique())
    fig, axes = plt.subplots(1, len(states), figsize=(8.5*len(states), height), sharey=True, squeeze=False)
    axes = axes[0]
    cmap = plt.get_cmap('RdBu').copy()
    cmap.set_bad('#e6e8eb')
    norm = TwoSlopeNorm(vmin=0, vcenter=.5, vmax=1)
    for ax, state in zip(axes, states):
        sub = summary[(summary.state == state) & (summary.conc == conc)]
        table = sub.pivot(index='metric', columns='probe', values='roc_auc').reindex(index=metrics, columns=probes)
        im = ax.imshow(np.ma.masked_invalid(table.to_numpy()), cmap=cmap, norm=norm, aspect='auto')
        for i, metric in enumerate(metrics):
            for j, probe in enumerate(probes):
                matches = sub[(sub.metric == metric) & (sub.probe == probe)]
                row = matches.iloc[0] if len(matches) else None
                val = table.iloc[i, j]
                constant = row is not None and row.n_unique_scores == 1
                text = f'{val:.3f}' + (' =' if constant else '') if np.isfinite(val) else 'NA'
                ax.text(j, i, text, ha='center', va='center', fontsize=8,
                        color='white' if np.isfinite(val) and (val < .22 or val > .78) else '#182936')
        labels = [m + (' ↓' if m in ('complex_pde', 'complex_ipde') else ' ↑') for m in metrics]
        ax.set_yticks(range(len(metrics)), labels, fontsize=8)
        ax.set_xticks(range(len(probes)), probes, rotation=40, ha='right', fontsize=9)
        ax.set_xlabel('Sonda'); ax.set_title(state.capitalize(), fontsize=13)
    axes[0].set_ylabel('Métrica de Boltz')
    title = 'Scores por cadena y pares dirigidos' if supplementary else 'Métricas globales de Boltz'
    if supplementary and 'n_receptor_chains' in summary:
        counts=summary.n_receptor_chains.dropna().unique()
        if len(counts)==1:title+=f' · receptor de {int(counts[0])} cadena(s)'
    fig.suptitle(f'{title} · {conc} copia' + ('s' if conc != 1 else ''), fontsize=15, y=.98)
    fig.text(.015, .012, '↑ mayor valor = mayor confianza; ↓ menor error = mayor confianza. '
             '= score constante. NA: no evaluable. Modelos 0–4; particiones de ejecución reunidas.', fontsize=8)
    left = (.32 if supplementary else .28) if len(states)==1 else (.21 if supplementary else .16)
    fig.subplots_adjust(left=left, right=.88, bottom=.24 if not supplementary else .10,
                        top=.87 if not supplementary else .94, wspace=.08)
    color_axis = fig.add_axes([.905, .24 if not supplementary else .10, .015, .63 if not supplementary else .84])
    fig.colorbar(im, cax=color_axis, label='AUC ROC (0,5 = sin discriminación)')
    fig.savefig(destination.with_suffix('.png'), dpi=200, bbox_inches='tight')
    fig.savefig(destination.with_suffix('.pdf'), bbox_inches='tight')
    return fig


def export_boltz_metric_heatmaps(summary, scalar, out):
    """Render existing AUC tables without rereading JSON or repeating bootstrap."""
    from matplotlib.backends.backend_pdf import PdfPages
    out = Path(out)
    primary = summary[summary.metric_family.eq('global')]
    chain_metrics = sorted(set(summary.metric)-set(scalar),
                           key=lambda m: (m.split('.')[0], tuple(map(int, m.split('.')[1:]))))
    with PdfPages(out/'heatmaps_auc_boltz.pdf') as pdf:
        for conc in sorted(primary.conc.unique()):
            fig = plot_boltz_auc_heatmap(primary, scalar, conc, out/f'heatmap_auc_x{conc}')
            pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)
            chain_summary=summary[summary.conc.eq(conc)&summary.metric.ne('')&~summary.metric_family.eq('global')]
            receptor_groups=list(chain_summary.groupby('n_receptor_chains')) if 'n_receptor_chains' in chain_summary else [(None,chain_summary)]
            for n_receptor,chain_group in receptor_groups:
                cm=[m for m in chain_metrics if chain_group.metric.eq(m).any()]
                if not cm:continue
                suffix=f'_receptor_x{int(n_receptor)}' if len(receptor_groups)>1 else ''
                fig=plot_boltz_auc_heatmap(chain_group,cm,conc,out/f'heatmap_chains_auc_x{conc}{suffix}',supplementary=True)
                plt.close(fig)
            for state in sorted(primary.state.unique()):
                folder = out/'matrices'/state; folder.mkdir(parents=True, exist_ok=True)
                sub = primary[(primary.conc == conc) & (primary.state == state)]
                for value in ['roc_auc', 'n_evaluated', 'n_positive', 'n_negative', 'roc_auc_ci_low', 'roc_auc_ci_high']:
                    sub.pivot(index='metric', columns='probe', values=value).reindex(scalar).to_csv(folder/f'{value}_x{conc}.csv')


def run_boltz_metric_heatmaps(input_dir, labels_dir, out, boot):
    """Reuse interaction labels and rank AUC for all confidence JSON parameters."""
    import hashlib
    from importlib import util

    input_dir, labels_dir, out = map(lambda p: Path(p).resolve(), [input_dir, labels_dir, out])
    if out in (input_dir, labels_dir):
        raise ValueError('Usar otra carpeta de salida para conservar resultados previos')
    out.mkdir(parents=True, exist_ok=True)
    paths = {'labels': labels_dir/'predictions_labeled.csv', 'inventory': input_dir/'inventory.csv',
             'previous_auc': labels_dir/'roc_summary.csv'}
    source_hashes = {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}
    # Reuse the indexer's canonical list instead of inventing another set of scores.
    spec = util.spec_from_file_location('boltz_index_metrics', ROOT/'scripts/01_build_index.py')
    indexer = util.module_from_spec(spec); spec.loader.exec_module(indexer)
    global_metrics = list(indexer.CONF_KEYS)
    signs = {m: METRICS.get(m, 1) for m in global_metrics}
    keys = ['group_id', 'state', 'model']
    labels = pd.read_csv(paths['labels'], low_memory=False)
    labels = labels.loc[labels.eligible].copy()
    inventory = pd.read_csv(paths['inventory'],low_memory=False)
    if 'n_prediction_protein_chains' in inventory:
        inventory['n_receptor_chains']=inventory.n_prediction_protein_chains.astype(int)
    else:
        inventory['n_receptor_chains']=inventory.reference_receptor_chains.str.count(',').add(1).fillna(1).astype(int) if 'reference_receptor_chains' in inventory else 1
    inventory=inventory[keys+['pdb_path','n_receptor_chains']]
    if labels.duplicated(keys).any() or inventory.duplicated(keys).any():
        raise ValueError('Clave de prediccion duplicada')
    data = labels.merge(inventory, on=keys, how='left', validate='one_to_one')
    if data.pdb_path.isna().any():
        raise ValueError('Predicciones elegibles sin estructura en el inventario')
    metadata = ['case_id', 'probe', 'conc', 'state', 'model', 'group_id', 'tag', 'dataset_origin', 'correct','n_receptor_chains']
    records, sources, schemas = [], [], set()
    original_confidence = data.confidence_score.to_numpy()
    for i, row in enumerate(data.itertuples(index=False)):
        pdb = Path(row.pdb_path)
        if not pdb.is_absolute(): pdb = ROOT/pdb
        path = pdb.with_name('confidence_' + pdb.stem + '.json')
        source = dict(group_id=row.group_id, state=row.state, model=int(row.model), path=str(path))
        try:
            raw = path.read_bytes(); payload = json.loads(raw)
            values = boltz_confidence_values(payload)
            unknown = set(payload) - set(global_metrics) - {'chains_ptm', 'pair_chains_iptm'}
            if unknown: raise ValueError(f'Metricas sin sentido de confianza definido: {unknown}')
            schemas.add(tuple(sorted(payload)))
            if not np.isclose(values.get('confidence_score', np.nan), original_confidence[i], rtol=0, atol=1e-12):
                raise ValueError(f'confidence_score difiere de la corrida previa: {path}')
            source.update(status='ok', sha256=hashlib.sha256(raw).hexdigest())
        except (OSError, json.JSONDecodeError) as exc:
            values = {}; source.update(status='error', error=f'{type(exc).__name__}: {exc}')
        records.append(values); sources.append(source)
        if (i+1) % 10000 == 0: print(f'Confianza JSON: {i+1}/{len(data)}', flush=True)
    values = pd.DataFrame(records)
    if set(values) & set(metadata): raise ValueError('Colision entre metrica y metadatos')
    data = pd.concat([data[metadata].reset_index(drop=True), values], axis=1)
    pd.DataFrame(sources).to_csv(out/'confidence_sources.csv', index=False)
    data.to_csv(out/'predictions_metrics.csv', index=False)
    scalar = global_metrics
    chain_metrics = sorted(set(values) - set(scalar), key=lambda m: (m.split('.')[0], tuple(map(int, m.split('.')[1:]))))
    all_metrics = scalar + chain_metrics
    rng = np.random.default_rng(20261106)
    rows, check_rows = [], []
    previous = pd.read_csv(paths['previous_auc'])
    previous = previous.loc[previous.step.eq(.05)].set_index(['probe', 'state', 'conc'])
    for (probe, state, conc), condition in data.groupby(['probe', 'state', 'conc'], sort=True):
        bootstrap_cache = {}
        metric_groups=[(metric,condition,np.nan) for metric in scalar]
        metric_groups += [(metric,g,count) for count,g in condition.groupby('n_receptor_chains') for metric in chain_metrics]
        for metric,group,n_receptor in metric_groups:
            if metric not in group or not group[metric].notna().any(): continue
            finite = np.isfinite(group[metric])
            g = group.loc[finite]
            sign = signs.get(metric, 1)
            scores = g[metric].to_numpy()*sign
            y = g.correct.to_numpy(bool)
            n_positive = int(y.sum()); n_negative = int((~y).sum())
            area = auc(y, scores)
            row = dict(probe=probe, state=state, conc=int(conc), metric=metric,
                       n_receptor_chains=n_receptor,
                       metric_family='global' if metric in scalar else metric.split('.')[0],
                       direction='higher' if sign == 1 else 'lower', score_sign=sign,
                       n_eligible=len(group), n_evaluated=len(g), n_missing=len(group)-len(g),
                       n_cases=g.case_id.nunique(), n_positive=n_positive, n_negative=n_negative,
                       n_unique_scores=len(np.unique(scores)), roc_auc=area,
                       status='ok' if n_positive and n_negative else 'single_class',
                       roc_auc_ci_low=np.nan, roc_auc_ci_high=np.nan, bootstrap_valid_auc=0,
                       ci_source='not_computed_supplementary')
            if metric in scalar:
                if metric == 'confidence_score' and len(g) == len(group):
                    old = previous.loc[(probe, state, conc)]
                    if not np.isclose(area, old.roc_auc, rtol=0, atol=1e-12):
                        raise AssertionError('La AUC confidence_score cambio')
                    row.update(roc_auc_ci_low=old.roc_auc_ci_low, roc_auc_ci_high=old.roc_auc_ci_high,
                               bootstrap_valid_auc=int(old.bootstrap_valid_auc), ci_source='previous_case_bootstrap_20261105')
                    check_rows.append(dict(probe=probe, state=state, conc=int(conc), roc_auc=area,
                                           previous_roc_auc=old.roc_auc, absolute_error=abs(area-old.roc_auc)))
                elif n_positive and n_negative:
                    signature = hashlib.sha256(scores.tobytes()+y.tobytes()+g.case_id.astype(str).str.cat(sep='\n').encode()).hexdigest()
                    if signature not in bootstrap_cache:
                        frame = g[['case_id', 'correct']].assign(confidence_score=scores)
                        ci = confidence_bootstrap(frame, boot, rng)
                        bootstrap_cache[signature] = {k: ci[k] for k in ('roc_auc_ci_low', 'roc_auc_ci_high', 'bootstrap_valid_auc')}
                    row.update(bootstrap_cache[signature], ci_source='case_bootstrap_20261106')
            rows.append(row)
        print(f'AUC + IC: {probe} {state} x{conc}; {len(rows)} celdas acumuladas', flush=True)
    summary = pd.DataFrame(rows)
    summary.to_csv(out/'auc_all_metrics.csv', index=False)
    primary = summary[summary.metric_family.eq('global')]
    primary.to_csv(out/'auc_global_metrics.csv', index=False)
    pd.DataFrame(check_rows).to_csv(out/'confidence_auc_parity.csv', index=False)
    export_boltz_metric_heatmaps(summary, scalar, out)
    # Validate the JSON-level snapshot, existing labels and the requested panel coverage.
    n_conditions=data.groupby(['probe','state','conc']).ngroups
    assert len(primary) == len(scalar)*n_conditions
    assert len(check_rows) == n_conditions, 'Faltan confidence_score para reproducir las AUC previas'
    assert ((summary.n_positive+summary.n_negative) == summary.n_evaluated).all()
    assert summary.roc_auc.dropna().between(0, 1).all()
    assert all(hashlib.sha256(path.read_bytes()).hexdigest() == source_hashes[name] for name, path in paths.items())
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    inputs={name: dict(path=str(path), sha256=source_hashes[name]) for name, path in paths.items()},
                    script=dict(path=str(Path(__file__).resolve()), sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
                    label='status ok and n_matched >= 1; any probe copy; existing eligible predictions',
                    scope='all_models 0-4; all_valid chemistry; source batches merged; Apo/Holo separate',
                    metrics_global=scalar, metrics_chain=chain_metrics, json_schemas=[list(x) for x in sorted(schemas)],
                    n_eligible=len(data), n_json_ok=sum(s['status'] == 'ok' for s in sources),
                    n_primary_auc=len(primary), n_supplementary_auc=len(summary)-len(primary),
                    score_direction=signs, auc='empirical rank AUC; ties half credit; lower-error metrics negated a priori',
                    bootstrap=boot, seed=20261106, bootstrap_unit='case_id, keeping models together',
                    ci_scope='global scalar metrics only; confidence_score CIs reused from prior run',
                    validation=dict(status='passed', confidence_auc_parity_checks=len(check_rows),
                                    max_confidence_auc_error=max(r['absolute_error'] for r in check_rows),
                                    source_inputs_unchanged=True),
                    chain_note='Exact JSON indices and directed pair scores; no averaging, no best-copy oracle, no chain permutation matching')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    description = '''# AUC de todas las métricas de confianza de Boltz

Tres figuras principales: `heatmap_auc_x1`, `heatmap_auc_x3` y `heatmap_auc_x5`, en PNG y PDF. Cada figura tiene Apo y Holo separados, métricas en Y y ocho sondas en X. `heatmaps_auc_boltz.pdf` reúne las tres figuras. Escala común 0–1 centrada en 0,5: no se ocultan AUC inferiores al azar.

Se reutilizan las etiquetas de `results_confidence_interactions/predictions_labeled.csv`: modelo correcto si cualquier copia recupera al menos una interacción del ligando de referencia. Se conservan los mismos controles de calidad y modelos 0–4, uniendo Set 1 y Set 2. No se repiten alineamientos ni detección de interacciones. Los modelos excluidos previamente siguen excluidos.

Las nueve métricas escalares provienen de los JSON `confidence_*.json`, mediante las rutas del inventario. Se reutiliza `CONF_KEYS` del script 01 y la función `auc` del script 08. PDE e iPDE se multiplican por −1 antes del cálculo porque menor error significa mayor confianza. Los demás scores se orientan a mayor confianza. La dirección se fija antes de observar las AUC: no se invierten métricas para forzar AUC mayores que 0,5. Se usan todos los valores distintos y empates, sin grillas de 0,05 y sin seleccionar un top de predicciones. Las métricas tienen escalas distintas.

`protein_iptm` se conserva aun cuando sea constante: una AUC de 0,5 con el signo `=` señala que el score no ordena modelos. NA significa que falta la métrica o una de las clases; no se imputa un cero. Si dos métricas coinciden se conservan ambas, sin presentarlas como evidencia independiente.

Los heatmaps complementarios `heatmap_chains_auc_x*` contienen todos los valores numéricos de `chains_ptm` y `pair_chains_iptm`. Se estratifican por número de cadenas receptoras cuando hay más de una configuración: el índice de una proteína adicional no se mezcla con el índice de una sonda. Se mantienen índices exactos y dirección del par (`pair_chains_iptm.i.j` es la entrada i,j del JSON); no se asume simetría ni se elige una copia usando el resultado del cristal. Los índices de copias equivalentes no definen posiciones biológicas comparables entre modelos. Las diagonales se conservan aunque repitan `chains_ptm`; estos paneles son exploratorios. No se sustituyen las etiquetas por aciertos de la cadena individual: el desenlace sigue siendo que alguna copia acierte.

Los IC 95 % de las nueve métricas globales se entregan en CSV: 1.000 remuestreos por caso por defecto, conservando juntos los modelos del caso, percentiles 2,5/97,5. Los IC de confidence_score se reutilizan del análisis previo y su AUC se verifica exactamente en las 48 condiciones. Para las otras métricas se usa la semilla 20261106. Los paneles complementarios por cadena no tienen IC. No se efectuaron pruebas de diferencias entre métricas, corrección de multiplicidad ni selección de umbral con validación independiente. Las cinco predicciones de un caso no se consideran casos independientes. Los IC no agrupan por familia proteica.

`auc_global_metrics.csv` contiene AUC e IC, dirección, valores únicos, casos, positivos, negativos, valores faltantes y N de cada celda. `auc_all_metrics.csv` agrega las métricas por cadena. `matrices/apo` y `matrices/holo` contienen matrices de AUC, IC y denominadores con los mismos ejes de las figuras. `predictions_metrics.csv` permite reconstruir cada celda; `confidence_sources.csv` registra cada JSON y SHA-256; `confidence_auc_parity.csv` verifica las AUC originales; `manifest.json` registra entradas, código, parámetros y validación.

El alcance de “todas las métricas” es el de los parámetros numéricos de los JSON de confianza. Los archivos matriciales PAE/PDE por átomo/token y los hiperparámetros de generación no se convierten aquí en nuevos scores agregados. La AUC mide discriminación frente a recuperación local de interacciones, no calibración ni afinidad. La comparación Apo/Holo y entre cantidades de copias sigue siendo descriptiva porque la cobertura de casos difiere.

Reproducir desde la raíz del proyecto:

```bash
python3 scripts/08_confidence_audit.py --boltz-metric-heatmaps \\
  --interaction-input results_apo_holo_interaction_pipeline \\
  --labels-input results_confidence_interactions \\
  --out results_boltz_metrics_interactions --bootstrap 1000
```
'''
    (out/'README.md').write_text(description)
    if n_conditions != 48:
        description=description.replace('Tres figuras principales: `heatmap_auc_x1`, `heatmap_auc_x3` y `heatmap_auc_x5`, en PNG y PDF.',
            'Figuras por cantidad de copias disponible: '+', '.join(f'`heatmap_auc_x{int(c)}`' for c in sorted(data.conc.unique()))+', en PNG y PDF.')
        description=description.replace('Cada figura tiene Apo y Holo separados, métricas en Y y ocho sondas en X.',
            'Cada figura muestra únicamente los estados disponibles ('+', '.join(sorted(data.state.unique()))+'), métricas en Y y sondas en X.')
        description=description.replace('reúne las tres figuras','reúne las figuras disponibles').replace('48 condiciones',f'{n_conditions} condiciones')
        description=description.replace('results_confidence_interactions/predictions_labeled.csv',str(paths['labels']))
        description=description.replace('results_apo_holo_interaction_pipeline',str(input_dir)).replace('--labels-input results_confidence_interactions','--labels-input '+str(labels_dir))
        description=description.replace('--out results_boltz_metrics_interactions','--out '+str(out))
        (out/'README.md').write_text(description)
    print(f'Heatmaps y tablas: {out}; {len(primary)} AUC globales, {len(summary)-len(primary)} por cadena', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=None)
    ap.add_argument('--interaction-input', type=Path, help='pipeline Apo/Holo: usa n_matched>=1 como etiqueta y confidence_score como filtro')
    ap.add_argument('--boltz-metric-heatmaps', action='store_true', help='AUC y heatmaps de todas las metricas JSON usando las etiquetas de interacciones existentes')
    ap.add_argument('--boltz-heatmaps-only', action='store_true', help='redibuja heatmaps desde auc_all_metrics.csv sin repetir calculos')
    ap.add_argument('--labels-input', type=Path, default=ROOT/'results_confidence_interactions', help='carpeta con predictions_labeled.csv y roc_summary.csv')
    ap.add_argument('--roc-dashboard-only', action='store_true', help='exporta un HTML autocontenido con los PNG ROC existentes; no recalcula metricas')
    ap.add_argument('--score-start', type=float, default=.90, help='primer umbral absoluto a marcar sobre la ROC completa')
    ap.add_argument('--score-steps', type=float, nargs='+', choices=[.05,.10], default=[.05,.10], help='pasos absolutos entre las marcas de score')
    ap.add_argument('--bootstrap', type=int, default=1000)
    args = ap.parse_args()
    if args.boltz_heatmaps_only:
        import hashlib
        folder = args.out or ROOT/'results_boltz_metrics_interactions'
        manifest = json.loads((folder/'manifest.json').read_text())
        export_boltz_metric_heatmaps(pd.read_csv(folder/'auc_all_metrics.csv'), manifest['metrics_global'], folder)
        manifest['renderer_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (folder/'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
        return
    if args.roc_dashboard_only:
        export_roc_dashboard(args.out or ROOT/'results_confidence_interactions')
        return
    if args.bootstrap < 100:
        ap.error('--bootstrap debe ser >= 100')
    if args.boltz_metric_heatmaps:
        run_boltz_metric_heatmaps(args.interaction_input or ROOT/'results_apo_holo_interaction_pipeline',
                                 args.labels_input, args.out or ROOT/'results_boltz_metrics_interactions', args.bootstrap)
        return
    if args.interaction_input:
        run_interaction_confidence(args.interaction_input,args.out or ROOT/'results_confidence_interactions',args.bootstrap,args.score_start,tuple(dict.fromkeys(args.score_steps)))
        return
    args.out=args.out or ROOT/'results_confidence_audit'
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261030)
    loaded = [load(s) for s in ['apo', 'holo']]
    data = pd.concat([x[0] for x in loaded], ignore_index=True)
    pd.DataFrame([q for x in loaded for q in x[1]]).to_csv(args.out/'qc.csv', index=False)
    pd.concat([x[3] for x in loaded], ignore_index=True).to_csv(args.out/'reference_qc.csv', index=False)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), bootstrap=args.bootstrap,
                    seed=20261030, sources=[x[2] for x in loaded],
                    analysis_groups=['set','probe','conc','scope'], pooled_probes=False)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rates, aucs, bins, selections = [], [], [], []
    for scope in ['model0', 'all_models']:
        subset = data[data.model.eq(0)] if scope == 'model0' else data
        for (state, probe, conc), g in subset.groupby(['set', 'probe', 'conc']):
            base = dict(scope=scope, set=state, probe=probe, conc=int(conc))
            for cut in [2, 4]:
                b = dict(base, cutoff_A=cut)
                filters = {'all': pd.Series(True, index=g.index),
                           'plddt_ge70': g.probe_plddt.ge(70), 'plddt_ge90': g.probe_plddt.ge(90),
                           'pae_le5': g.probe_pae.le(5), 'pae_le10': g.probe_pae.le(10),
                           'plddt_ge90_and_pae_le5': g.probe_plddt.ge(90) & g.probe_pae.le(5),
                           'iptm_ge0.8': g.iptm.ge(.8), 'confidence_ge0.8': g.confidence_score.ge(.8)}
                for metric, sign in METRICS.items():
                    finite = g[np.isfinite(g[metric])]
                    if len(finite):
                        t = (sign*finite[metric]).quantile(.9)
                        filters[f'top10pct_{metric}'] = (sign*g[metric]).ge(t)
                    aucs.append(dict(b, metric=metric, n=len(finite),
                                     n_hit=int(finite.min_dist.le(cut).sum()),
                                     auc=auc(finite.min_dist.le(cut), sign*finite[metric])))
                for name, sel in filters.items():
                    rates.append(dict(b, filter=name, **rate_row(g, sel, cut, args.bootstrap, rng)))
                selections.extend(dict(b, **row) for row in selection_rows(g, cut))
                for metric, edges in [('probe_plddt', [0,20,40,60,70,80,90,100.01]),
                                      ('probe_pae', [0,3,5,8,10,12,15,20,np.inf])]:
                    cats = pd.cut(g[metric], edges, right=False)
                    for interval, sub in g.groupby(cats, observed=True):
                        bins.append(dict(b, metric=metric, bin=str(interval),
                                         left=interval.left, right=interval.right,
                                         **rate_row(sub, pd.Series(True, index=sub.index), cut, args.bootstrap, rng)))
    rates, aucs, bins, selections = map(pd.DataFrame, [rates, aucs, bins, selections])
    for name, frame in [('thresholds', rates), ('auc', aucs), ('confidence_bins', bins), ('copy_selection', selections)]:
        frame.to_csv(args.out/f'{name}.csv', index=False)
    # Los ejemplos incluyen ruta de la estructura y cadena para inspeccion visual.
    examples = data[data.model.eq(0) & data.probe_plddt.ge(90) & data.probe_pae.le(5) & data.min_dist.gt(4)].copy()
    indexes = pd.concat([pd.read_csv(ROOT/f'results_{s}/index.csv')[KEY+['pdb_path']] for s in ['apo', 'holo']])
    examples.merge(indexes, on=KEY, validate='many_to_one').sort_values('min_dist', ascending=False).to_csv(
        args.out/'high_confidence_far_from_ligand.csv', index=False)
    interactions = interaction_audit(data, args.bootstrap, rng, args.out)
    render_by_probe(rates, aucs, bins, selections, interactions, manifest, args.out)
    print((args.out/'informe.md').read_text())


def render_by_probe(rates,aucs,bins,selections,interactions,manifest,out):
    links=['# Confianza y acierto separados por sonda','','Tasas, AUC, intervalos de confianza, cuantiles y seleccion de copias se calculan dentro de cada tipo de sonda, separados ademas por Apo/Holo, cantidad de copias y alcance de modelos. No hay promedios entre sondas.','']
    for probe in sorted(rates.probe.unique()):
        folder=out/'by_probe'/probe
        folder.mkdir(parents=True,exist_ok=True)
        frames=[f[f.probe.eq(probe)].copy() for f in [rates,aucs,bins,selections,interactions]]
        rr,aa,bb,ss,ii=frames
        plot(bb,ss,folder)
        report(rr,aa,ss,ii,manifest,folder)
        for name,frame in zip(['thresholds','auc','confidence_bins','copy_selection','interaction_confidence'],frames):
            frame.to_csv(folder/f'{name}.csv',index=False)
        links.append(f'- [{probe}](by_probe/{probe}/informe.md)')
    links+=['','Los CSV conjuntos conservan probe en cada fila. El informe previo que agrupaba sondas queda sustituido por estos resultados.','']
    (out/'informe.md').write_text('\n'.join(links))
    for name in ['probe_plddt_vs_localizacion.png','probe_pae_vs_localizacion.png','seleccion_de_copias.png']:
        (out/name).unlink(missing_ok=True)


def plot(bins, selections, out):
    assert bins.probe.nunique()==1 and selections.probe.nunique()==1, 'No mezclar sondas'
    probe=bins.probe.iloc[0]
    for metric, title in [('probe_plddt', 'pLDDT de la sonda (mayor = mas confianza)'),
                          ('probe_pae', 'PAE de interfaz de la sonda (menor = mas confianza)')]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
        for ax, conc in zip(axes, [1,3,5]):
            for state, color in [('apo', '#c65829'), ('holo', '#216bb1')]:
                sub = bins[(bins.scope=='model0') & (bins.cutoff_A==2) & (bins.metric==metric)
                           & (bins['set']==state) & (bins.conc==conc)].sort_values('left')
                x = np.arange(len(sub))
                y = sub.hit_rate.to_numpy()*100
                err = np.vstack([y-sub.ci_low.to_numpy()*100, sub.ci_high.to_numpy()*100-y])
                ax.errorbar(x + (-.06 if state=='apo' else .06), y, yerr=err, marker='o', color=color,
                            label=state.capitalize(), capsize=3)
                for xi, yi, n in zip(x, y, sub.n_selected):
                    ax.annotate(str(n), (xi, yi), xytext=(0, 9 if state=='holo' else -15),
                                textcoords='offset points', ha='center', fontsize=6, color=color)
                ax.set_xticks(x, sub.bin, rotation=55, ha='right', fontsize=7)
            ax.set_title(f'x{conc}'); ax.set_ylim(-5,110); ax.grid(alpha=.2); ax.legend()
        axes[0].set_ylabel('Sondas a <= 2 A del ligando (%)')
        fig.suptitle(probe+' — '+title+'\nMuestra 0; IC 95% por bootstrap de casos; numeros = copias')
        fig.tight_layout(); fig.savefig(out/f'{metric}_vs_localizacion.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11,4), sharey=True)
    names = ['random_copy_expected','max_confidence_probe_plddt','max_confidence_probe_pae','oracle_nearest_crystal']
    labels = ['Aleatoria (esperanza)', 'Mayor pLDDT', 'Menor PAE', 'Mas cercana al cristal']
    for ax, state in zip(axes, ['apo','holo']):
        for conc, color in [(1,'#a4c9e7'),(3,'#4a97cf'),(5,'#164b79')]:
            sub = selections[(selections.scope=='model0') & (selections.cutoff_A==2)
                             & (selections['set']==state) & (selections.conc==conc)].set_index('strategy').reindex(names)
            ax.plot(range(4),sub.hit_rate*100, marker='o',label=f'x{conc}',color=color)
        ax.set_xticks(range(4), labels,rotation=25,ha='right',fontsize=8)
        ax.set_title(state.capitalize()); ax.set_ylim(0,105); ax.grid(alpha=.2); ax.legend()
    axes[0].set_ylabel('Predicciones con copia elegida a <= 2 A (%)')
    fig.suptitle(probe+' — Elegir una copia por prediccion; muestra 0\nLa mas cercana al cristal es un techo retrospectivo')
    fig.tight_layout(); fig.savefig(out/'seleccion_de_copias.png',dpi=180); plt.close(fig)


def report(rates, aucs, selections, interactions, manifest, out):
    assert rates.probe.nunique()==1 and aucs.probe.nunique()==1, 'No mezclar sondas'
    probe=rates.probe.iloc[0]
    r = rates[(rates.scope=='model0') & (rates.cutoff_A==2)]
    dates = sorted({s['inputs']['probe_runs.csv']['mtime_utc'][:10] for s in manifest['sources']})
    lines = [f'# {probe}: confianza de Boltz frente al ligando cristalografico', '', 'Todas las comparaciones de este informe corresponden exclusivamente a esta sonda.', '',
             f'Analisis de las mediciones guardadas del paso 3 (fechas UTC de los CSV: {", ".join(dates)}). La unidad principal es una copia de sonda de la muestra 0.', '',
             '## Que se mide', '',
             'Se superpone la proteina predicha sobre la cadena holo y se usa la distancia minima entre atomos pesados de sonda y ligando cristalografico. Acierto de localizacion: distancia <= 2 A; sensibilidad: <= 4 A. Esto mide proximidad/solapamiento espacial, no RMSD de pose ni orientacion correcta ni reproduccion de interacciones quimicas. Las sondas y el ligando pueden ser moleculas distintas. Una distancia muy pequena tampoco valida por si sola la geometria.', '',
             'pLDDT/PAE y los scores globales se comparan con este acierto observado. Un score de 0.9 o pLDDT 90 no equivale aqui a 90% de probabilidad de localizacion correcta. Se evalua la fiabilidad empirica y la discriminacion, no la calibracion de una probabilidad declarada.', '',
             '## Cuantas sondas confiables estan cerca', '',
             'Porcentajes por copia; entre parentesis: n de copias seleccionadas. PAE en A. Los umbrales son descriptivos, no umbrales optimizados o validados en casos externos.', '',
             '| Set | Copias | Todas | pLDDT >= 90 | PAE <= 5 | Ambos |',
             '|---|---:|---:|---:|---:|---:|']
    for (state, conc), sub in r.groupby(['set','conc']):
        v = sub.set_index('filter')
        vals = [f'{100*v.loc[f,"hit_rate"]:.1f}% ({int(v.loc[f,"n_selected"])})' for f in ['all','plddt_ge90','pae_le5','plddt_ge90_and_pae_le5']]
        lines.append(f'| {state.capitalize()} | x{conc} | '+' | '.join(vals)+' |')
    lines += ['', 'Hay pocas copias en los filtros mas exigentes: un 100% basado en 2 copias no permite concluir fiabilidad alta. Los IC 95% de las tasas estan en thresholds.csv: bootstrap de casos completos, conservando juntas sondas y muestras del mismo caso (1000 remuestreos por defecto). Con grupos pequenos o sin fallos observados, estos IC empiricos pueden ser degenerados y no representan incertidumbre sobre casos nuevos. Los casos distintos se tratan como independientes; la homologia entre casos podria reducir la independencia. Tasas ponderadas por copia: los casos con mas sondas aportan mas observaciones.', '',
              '## Que metrica distingue mejor cerca/lejos', '',
              'AUC ROC por copia (0.5 = discriminacion al azar; 1 = separacion perfecta). Para PAE/PDE se invierte el signo. La tabla completa incluye desgloses por tipo de sonda; las diferencias descriptivas de AUC no tienen prueba de significacion.', '',
              '| Set | Copias | pLDDT sonda | PAE sonda | ipTM | Confidence score |', '|---|---:|---:|---:|---:|---:|']
    a = aucs[(aucs.scope=='model0') & (aucs.cutoff_A==2)]
    for (state, conc), sub in a.groupby(['set','conc']):
        v = sub.set_index('metric').auc
        lines.append(f'| {state.capitalize()} | x{conc} | '+' | '.join(f'{v[m]:.3f}' for m in ['probe_plddt','probe_pae','iptm','confidence_score'])+' |')
    lines += ['', '## Se puede elegir la copia correcta sin mirar el cristal', '',
              'Porcentaje de predicciones con la copia elegida a <= 2 A. Aleatoria es la esperanza exacta de elegir uniformemente entre copias; el oraculo selecciona conociendo el cristal y muestra el maximo acierto de localizacion disponible. Los empates de confianza se resuelven por cadena, sin usar el cristal. Si ninguna copia tiene un score valido, la estrategia se abstiene y esa prediccion no cuenta como acierto; todas las estrategias usan el mismo denominador. El CSV incluye abstenciones y tasa condicional entre selecciones.', '',
              '| Set | Copias | Aleatoria | Mayor pLDDT | Menor PAE | Oraculo |', '|---|---:|---:|---:|---:|---:|']
    s = selections[(selections.scope=='model0') & (selections.cutoff_A==2)]
    for (state, conc), sub in s.groupby(['set','conc']):
        v = sub.set_index('strategy').hit_rate
        lines.append(f'| {state.capitalize()} | x{conc} | '+' | '.join(f'{100*v[m]:.1f}%' for m in ['random_copy_expected','max_confidence_probe_plddt','max_confidence_probe_pae','oracle_nearest_crystal'])+' |')
    lines += ['', '## Coincidencia con posiciones de interaccion del cristal', '',
              'Criterio adicional del paso 7: al menos un grupo funcional de la copia esta a < 1.5 A de una posicion de interaccion del ligando cristalografico y es del mismo tipo quimico. Solo se incluyen pares caso-sonda cuyo cristal ofrece algun sitio de ese tipo y copias con resultados del paso 7 (muestra 0). Es una coincidencia espacial de grupos compatibles; no verifica por si sola orientacion, angulos o contacto con el mismo residuo proteico.', '',
              '| Set | Copias | Todas: coincidencia quimica | pLDDT >= 90: coincidencia quimica |',
              '|---|---:|---:|---:|']
    if not interactions.empty:
        for (state, conc), sub in interactions.groupby(['set','conc']):
            v = sub.set_index('filter')
            vals = [f'{100*v.loc[f,"chemical_match_rate"]:.1f}% ({int(v.loc[f,"n_selected"])})'
                    for f in ['all','plddt_ge90']]
            lines.append(f'| {state.capitalize()} | x{conc} | '+' | '.join(vals)+' |')
    lines += ['', 'Los conteos e IC estan en interaction_confidence.csv; interaction_coverage.csv registra la cobertura del paso 7. Los porcentajes de esta tabla tienen un universo elegible diferente del analisis de proximidad.', '',
              '## Alcance y controles', '',
              'Se mantienen el QC configurado (ligando identificado, RMSD del nucleo CA <= 2 A e identidad >= 0.9) y la separacion Apo/Holo y x1/x3/x5. Ademas se exige al menos un residuo del sitio en la cadena de referencia (n_site_res > 0). Esto excluye referencias sin contacto con la cadena evaluada, como Clu10545 / 2C5C / GLA1070 (ligando en cadena C, receptor evaluado A, cero residuos del sitio): no se atribuye ese desacuerdo al modelo. reference_qc.csv conserva estas banderas para todos los casos. No se exige que la sonda predicha este in_site: ese filtro eliminaria parte de los errores que interesa medir. PAE ausente queda excluido de filtros/curvas/AUC de PAE; los conteos validos se guardan. No se usa best_probe_plddt de probe_runs, ya que corresponde a la copia elegida por distancia al cristal.', '',
              'El analisis principal usa model0. Todos los CSV incluyen all_models como sensibilidad; las cinco muestras no se consideran cinco casos independientes. El IC de cada grupo remuestrea casos. x1/x3/x5 contienen conjuntos distintos de casos, por lo que su comparacion no estima un efecto causal de agregar sondas. Este analisis es exploratorio, sin entrenar o validar umbrales en un conjunto independiente.', '',
              'Cobertura de los archivos actuales (confidence JSON presentes; no implica que cada estructura este completa):', '']
    for src in manifest['sources']:
        lines.append(f'- {src["set"].capitalize()}: {src["measured"]} predicciones medidas; {src["current_confidence_files"]} JSON actuales; {src["current_not_measured"]} JSON sin medicion en esta foto.')
        lines.append(f'  Casos de referencia con sitio vacio excluidos: {src["n_reference_cases_empty_site"]}.')
    lines += ['', 'Las corridas adicionales necesitan actualizar los pasos 01-03 antes de incorporarlas. No se sobrescribieron las mediciones previas. manifest.json registra fuentes, fechas, QC y semilla.', '',
              '## Archivos', '',
              '- thresholds.csv: tasas, falsos positivos de localizacion entre seleccionadas, cobertura, recall e IC por filtro. false_placement_rate = 1 - precision; no es la tasa de falsos positivos sobre todos los negativos.',
              '- auc.csv: discriminacion por metrica y sonda.',
              '- confidence_bins.csv y figuras: tasa observada por intervalo de confianza (no diagrama de calibracion probabilistica).',
              '- copy_selection.csv y seleccion_de_copias.png: seleccion por confianza frente a aleatoria y oraculo.',
              '- high_confidence_far_from_ligand.csv: ejemplos con pLDDT >= 90, PAE <= 5 y distancia > 4 A, con PDB y cadena.',
              '- qc.csv: exclusiones por muestra y set.', '',
              'Reproducir: `python scripts/08_confidence_audit.py`.', '']
    (out/'informe.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()

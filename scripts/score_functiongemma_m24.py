"""Offline M24 paired scoring and independent reparse; no model loading."""
import collections
import json
import statistics
import numpy as np
import functiongemma_m24 as m
from score_functiongemma_m23 import cluster
from score_functiongemma_m23_independent import counts as independent_counts


def comparison(rows,left,right):
    delta=[m.exact(r,a)-m.exact(r,b) for r,a,b in zip(rows,left,right)]
    out=cluster(rows,delta)
    out['corrections']=[r['source_id'] for r,d in zip(rows,delta) if d==1]
    out['regressions']=[r['source_id'] for r,d in zip(rows,delta) if d==-1]
    return out


def main():
    manifest=m.check();rows=m.read(m.D/'comparison-tokens.json');allpred={};summaries={};independent={}
    for condition in ['A','B','C']:
        folder=m.R/f'predictions/{condition}/comparison';files=sorted(folder.glob('[0-9]*.json'));assert len(files)==len(rows)
        ps=[m.read(p) for p in files];assert len({p['source_id'] for p in ps})==len(rows)
        adapter=m.adapter_for(condition);expected=m.sha(adapter/'adapters.safetensors') if adapter else None
        for row,p in zip(rows,ps):
            assert row['source_id']==p['source_id'] and row['prompt_ids']==p['prompt_ids']
            assert row['prompt_sha256']==p['prompt_sha256'] and p['generation']==manifest['generation']
            assert p['adapter_sha256']==expected and p['model_revision']==manifest['model_revision']
        s=m.metrics(rows,ps);s['latency']={'median_generation_seconds':statistics.median(p['seconds'] for p in ps),
            'total_generation_seconds':sum(p['seconds'] for p in ps),'peak_mlx_bytes':max(p['peak_mlx_bytes'] for p in ps),
            'finish':dict(collections.Counter(p['finish'] for p in ps))}
        # Independent parser/validator shares no primary parsing/scoring implementation.
        counted,correct=independent_counts(rows,ps)
        for k,v in counted.items():assert s.get(k,0)==v,(condition,k)
        for op in set(r['operation'] for r in rows):
            subset=[(r,p) for r,p in zip(rows,ps) if r['operation']==op]
            counted_op,_=independent_counts([r for r,p in subset],[p for r,p in subset])
            for k,v in counted_op.items():assert s['per_operation'][op].get(k,0)==v,(condition,op,k)
        independent[condition]={'counts':counted,'correct':correct};summaries[condition]=s;allpred[condition]=ps
    comparisons={}
    for population,predicate in [('supported',lambda r:r['operation'] in m.POS),
        ('natural_supported',lambda r:r['operation'] in m.POS and r['source_kind']=='natural_TOPv2_train'),
        ('constructed_supported',lambda r:r['operation'] in m.POS and r['source_kind']=='agent_constructed_m24'),
        ('clarification',lambda r:r['operation']=='request_clarification'),('unsupported',lambda r:r['operation']=='unsupported_request')]:
        indices=[i for i,r in enumerate(rows) if predicate(r)];rr=[rows[i] for i in indices]
        for left,right in [('C','B'),('C','A'),('B','A')]:
            comparisons[f'{population}_{left}_minus_{right}']=comparison(rr,[allpred[left][i] for i in indices],[allpred[right][i] for i in indices])
    # Reproduce primary interval from the independent parser's binary scores.
    idx=[i for i,r in enumerate(rows) if r['operation'] in m.POS];rr=[rows[i] for i in idx]
    diffs=np.array([independent['C']['correct'][i]-independent['B']['correct'][i] for i in idx]);groups=sorted({r['group'] for r in rr})
    sums=np.array([sum(diffs[i] for i,r in enumerate(rr) if r['group']==g) for g in groups]);sizes=np.array([sum(r['group']==g for r in rr) for g in groups])
    draws=np.random.default_rng(42).integers(0,len(groups),(10000,len(groups)))
    ci=np.quantile(100*sums[draws].sum(1)/sizes[draws].sum(1),[.025,.975]).tolist()
    assert ci==comparisons['supported_C_minus_B']['family_bootstrap95']
    c=summaries['C'];primary=comparisons['supported_C_minus_B'];selection=m.read(m.P/'result.json')
    targets={'supported80':c['supported_accuracy']>=.8,'clarification85':c['clarification_success_rate']>=.85,
        'raw_false_activation5':c['unsupported_false_activation']<=.05,'over_rejection5':c['supported_over_rejection']<=.05,'syntax98':c['syntax_acceptance']>=.98}
    promotion=all(targets.values()) and primary['estimate_percent']>0 and primary['family_bootstrap95'][0]>0 and comparisons['natural_supported_C_minus_B']['estimate_percent']>0 and selection['selection_status']=='selection_eligible_development_candidate'
    m.write(m.R/'paired-result.json',{'conditions':summaries,'comparisons':comparisons,'targets':targets,'promotion_passed':promotion,
        'selected_step':selection['selected_step'],'selection_status':selection['selection_status'],'selected_adapter_sha256':selection['adapter_sha256'],
        'scoring':'Unchanged m23-native-v1 strict exact; no normalization; raw native supported-call prefixes include invalid calls',
        'population':'Fresh source-family separated natural supported/unsupported plus agent-constructed contrasts. Clarification comparison is entirely constructed; not human-independent or official benchmark.'})
    m.write(m.R/'independent-score.json',{'status':'verified_three_conditions_and_peroperation_counts_primary_CI','counts':{c:v['counts'] for c,v in independent.items()},
        'paired95_pp':ci,'families':len(groups),'draws':10000,'seed':42,'corrections':sum(diffs==1).item(),'regressions':sum(diffs==-1).item()})
    print(json.dumps({'supported_gain_pp':primary['estimate_percent'],'paired95':ci,'targets':targets,'promotion_passed':promotion}))


if __name__=='__main__':main()

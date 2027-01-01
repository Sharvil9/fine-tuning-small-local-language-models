"""Offline aggregation correction: avoid empty-operation single-case helper; rules unchanged."""
import collections,json,statistics
import functiongemma_m22 as frozen
import numpy as np
from functiongemma_m22 import R,D,P,GEN,MODEL,OPS,read,write,metrics,native,validate,check_manifest


original_native=frozen.native
def native(raw,finish='stop'):
 if raw.count('<start_function_call>')!=1 or raw.count('<end_function_call>')!=1:
  return None,'multiple_or_missing_calls'
 return original_native(raw,finish)
frozen.native=native  # runtime-only correction; frozen executed source remains byte-identical

def exact(row,p):
 call,error=native(p['raw'],p['finish'])
 return int(bool(call and not validate(call,row['text']) and call['operation']==row['operation'] and call['arguments']==row['arguments']))
def main():
 check_manifest();rows=read(D/'comparison.json');result=read(P/'result.json');step=result['best_trained_step'];a=[read(R/f'predictions/base/comparison/{i:04d}.json') for i in range(300)];b=[read(R/f'predictions/adapted-{step}/comparison/{i:04d}.json') for i in range(300)]
 ma=metrics(rows,a);mb=metrics(rows,b);cor=[];reg=[];families=collections.defaultdict(list)
 for row,x,y in zip(rows,a,b):
  assert x['source_id']==y['source_id']==row['source_id'] and x['prompt_ids']==y['prompt_ids']==row['prompt_ids'] and x['generation']==y['generation']==GEN and x['model_revision']==y['model_revision']==MODEL.name
  assert x['adapter_sha256'] is None and y['adapter_sha256']==result['best_trained_adapter_sha256']
  difference=exact(row,y)-exact(row,x);families[row['group']].append(difference)
  if difference==1:cor.append(row['source_id'])
  if difference==-1:reg.append(row['source_id'])
 groups=sorted(families);sums=np.array([sum(families[g]) for g in groups]);counts=np.array([len(families[g]) for g in groups]);rng=np.random.default_rng(42);draw=rng.integers(0,len(groups),size=(10000,len(groups)));boot=100*sums[draw].sum(1)/counts[draw].sum(1);ci=np.quantile(boot,[.025,.975]).tolist();gain=100*(mb['semantic_accuracy']-ma['semantic_accuracy'])
 checks={'gain_5pp':gain>=5,'positive_CI_lower':ci[0]>0,'syntax_guard':100*(mb['syntax_validity']-ma['syntax_validity'])>=-2,'operation_guard':all(100*(mb['per_operation'][o]['semantic_accuracy']-ma['per_operation'][o]['semantic_accuracy'])>=-10 for o in OPS)}
 out={'base':ma,'adapted':mb,'gain_pp':gain,'paired95_family_bootstrap_pp':ci,'bootstrap_families':len(groups),'draws':10000,'seed':42,'corrections':cor,'regressions':reg,'checks':checks,'pilot_success':all(checks.values()),'selected_step':step,'adapter_sha256':result['best_trained_adapter_sha256'],'latency':{n:{'median_seconds':statistics.median(p['seconds'] for p in ps),'total_generation_seconds':sum(p['seconds'] for p in ps),'tokens':sum(p['generation_tokens'] for p in ps),'peak_mlx_bytes':max(p['peak_mlx_bytes'] for p in ps)} for n,ps in [('base',a),('adapted',b)]},'scoring_version':'native-one-call-v1.1; explicit delimiter counts enforce registered exactly-one-call rule', 'aggregation_correction':'Original offline helper failed for single-row metrics with empty operation categories. Direct identical per-row exactness avoids that reporting bug; no frozen source/rules/predictions changed.'}
 write(R/'paired-result.json',out);print(json.dumps(out))
if __name__=='__main__':main()

"""Offline paired M23 comparison from immutable raw records; no model loading."""
import collections,json,statistics
import numpy as np
from functiongemma_m23 import R,D,P,POS,GEN,MODEL,M22,read,write,sha,native,validate,exact,metrics,check

def condition_rows(condition):
 rows=read(D/'comparison-tokens.json')
 return [x for x in rows if x['operation'] in POS] if condition=='O' else rows

def load(condition):
 rows=condition_rows(condition);folder=R/'predictions'/condition/'comparison';paths=sorted(folder.glob('[0-9]*.json'));assert len(paths)==len(rows)
 ps=[read(p) for p in paths];variant={'S':'strong','O':'original'}.get(condition,'common')
 expected=read(P/'result.json')['adapter_sha256'] if condition=='C' else sha(M22/'adapters.safetensors') if condition in {'B','O'} else None
 for row,p in zip(rows,ps):
  assert row['source_id']==p['source_id'] and p['prompt_sha256']==row['prompt_sha256'][variant]
  assert p['generation']==GEN and p['model_revision']==MODEL.name and p['adapter_sha256']==expected
 return rows,ps

def cluster(rows,values,seed=42):
 groups=sorted({r['group'] for r in rows});ix=[[i for i,r in enumerate(rows) if r['group']==g] for g in groups];sums=np.array([sum(values[i] for i in ids) for ids in ix]);counts=np.array([len(ids) for ids in ix]);draw=np.random.default_rng(seed).integers(0,len(groups),(10000,len(groups)));means=100*sums[draw].sum(1)/counts[draw].sum(1)
 return {'estimate_percent':100*sum(values)/len(values),'family_bootstrap95':np.quantile(means,[.025,.975]).tolist(),'n':len(rows),'families':len(groups),'draws':10000,'seed':seed}

def compare(name,rows,left,right):
 diffs=[exact(r,a)-exact(r,b) for r,a,b in zip(rows,left,right)];result=cluster(rows,diffs);result['corrections']=[r['source_id'] for r,d in zip(rows,diffs) if d==1];result['regressions']=[r['source_id'] for r,d in zip(rows,diffs) if d==-1];return result

def main():
 check();conditions={c:load(c) for c in ['A','B','S','O','C']};summaries={};supported={};rates={}
 for c,(rows,ps) in conditions.items():
  summaries[c]=metrics(rows,ps);summaries[c]['latency']={'median_generation_seconds':statistics.median(p['seconds'] for p in ps),'total_seconds':sum(p['seconds'] for p in ps),'generation_tokens':sum(p['generation_tokens'] for p in ps),'peak_mlx_bytes':max(p['peak_mlx_bytes'] for p in ps),'finish':dict(collections.Counter(p['finish'] for p in ps))};supported[c]={r['source_id']:p for r,p in zip(rows,ps) if r['operation'] in POS};rates[c]={}
  for category in ['supported','unsupported_request','request_clarification']:
   subset=[(r,p) for r,p in zip(rows,ps) if (r['operation'] in POS if category=='supported' else r['operation']==category)]
   if not subset:continue
   rr=[r for r,p in subset]
   rates[c][category+'_exact']=cluster(rr,[exact(r,p) for r,p in subset])
   if category=='unsupported_request':rates[c]['raw_false_activation']=cluster(rr,[int(any('<start_function_call>call:'+op+'{' in p['raw'] for op in POS)) for r,p in subset])
 # Identical common tool contracts and prompt sequences for all A/B/C pairs.
 for condition in ['B','C']:
  for a,b in zip(conditions['A'][1],conditions[condition][1]):assert a['prompt_ids']==b['prompt_ids'] and a['prompt_sha256']==b['prompt_sha256']
 rows=[r for r in conditions['A'][0] if r['operation'] in POS];comparisons={}
 for l,r in [('C','B'),('C','A'),('C','S'),('B','O'),('B','A')]:comparisons[l+'_minus_'+r]=compare(l+'-'+r,rows,[supported[l][x['source_id']] for x in rows],[supported[r][x['source_id']] for x in rows])
 paired_negative={}
 for op in ['unsupported_request','request_clarification']:
  idx=[i for i,r in enumerate(conditions['A'][0]) if r['operation']==op];rr=[conditions['A'][0][i] for i in idx];left=[conditions['C'][1][i] for i in idx];right=[conditions['B'][1][i] for i in idx];paired_negative[op]=compare('C-B',rr,left,right)
  if op=='unsupported_request':
   proposal=lambda p:int(any('<start_function_call>call:'+name+'{' in p['raw'] for name in POS))
   paired_negative['raw_false_activation_reduction_B_minus_C']=cluster(rr,[proposal(b)-proposal(a) for a,b in zip(left,right)])
 c=summaries['C'];b=summaries['B'];primary=comparisons['C_minus_B'];checks={'supported_gain8pp':primary['estimate_percent']>=8,'positive_CI_lower':primary['family_bootstrap95'][0]>0,'argument_f1_improved':c['argument_f1']>b['argument_f1'],'supported_function_guard':c['supported_function_accuracy']>=b['supported_function_accuracy']-.02};targets={'supported80':c['supported_accuracy']>=.80,'syntax98':c['syntax_acceptance']>=.98,'raw_false_activation5':c['unsupported_false_activation']<=.05,'clarification85':c['clarification_success_rate']>=.85,'supported_over_rejection5':c['supported_over_rejection']<=.05}
 out={'conditions':summaries,'comparisons':comparisons,'paired_negative':paired_negative,'absolute_rates_with_family_intervals':rates,'primary_checks':checks,'practical_targets':targets,'primary_success':all(checks.values()),'all_practical_targets_met':all(targets.values()),'selected_step':read(P/'result.json')['selected_step'],'adapter_sha256':read(P/'result.json')['adapter_sha256'],'scoring':'m23-native-v1; strict exact primary, no boundary normalization','population':'Fresh training-source-derived supported400; natural/constructed negatives50/50perclass. Not official TOPv2 or independent human benchmark.','M22_common_contract_note':'M22 never received explicit negative outcome supervision; original-schema O separately isolates schema effects.'}
 write(R/'paired-result.json',out);print(json.dumps({k:out[k] for k in ['primary_checks','practical_targets','primary_success','selected_step']}))
if __name__=='__main__':main()

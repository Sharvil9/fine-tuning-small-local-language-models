"""Independent CPU reparse/count/primary-CI reproduction. No model imports."""
import collections,json,re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'runs/functiongemma-m23';POS={'draft_reminder','find_reminders','preview_removal'};OPS=POS|{'request_clarification','unsupported_request'}
def read(p):return json.loads(p.read_text())
def parse(raw,finish):
 if finish!='stop' or raw.count('<start_function_call>')!=1 or raw.count('<end_function_call>')!=1:return None
 m=re.fullmatch(r'<start_function_call>call:([a-z_]+)\{(.*)\}<end_function_call>',raw.strip(),re.S)
 if not m:return None
 parts=m[2].split('<escape>');args={}
 if parts==['']:return m[1],args
 if len(parts)%2!=1 or parts[-1]!='':return None
 for i in range(0,len(parts)-1,2):
  k=parts[i]
  if i:
   if not k.startswith(','):return None
   k=k[1:]
  if not re.fullmatch('[a-z_]+:',k) or k[:-1] in args:return None
  args[k[:-1]]=parts[i+1]
 return m[1],args

def valid(op,args,text,original):
 if op not in (POS if original else OPS):return False
 if op in POS:
  return not (set(args)-{'task','when'}) and (op=='find_reminders' or bool(args.get('task','').strip())) and all(v.strip() and v in text for v in args.values())
 if op=='unsupported_request':return not args
 return set(args)=={'field'} and args['field'] in {'task','operation'}
def counts(rows,ps):
 c=collections.Counter();correct=[]
 for r,p in zip(rows,ps):
  parsed=parse(p['raw'],p['finish']);op,args=parsed if parsed else (None,{});ok=bool(parsed and valid(op,args,r['text'],p['variant']=='original'));joint=bool(ok and op==r['operation'] and args==r['arguments']);correct.append(int(joint));supported=r['operation'] in POS
  raw_positive=any('<start_function_call>call:'+name+'{' in p['raw'] for name in POS);raw_negative=any('<start_function_call>call:'+name+'{' in p['raw'] for name in OPS-POS)
  c['n']+=1;c['joint']+=joint;c['function']+=op==r['operation'];c['syntax']+=parsed is not None;c['valid']+=ok;c['raw_supported_call']+=raw_positive;c['accepted_supported_call']+=ok and op in POS;c['correct_accepted_supported_call']+=supported and joint
  if supported:
   c['supported_n']+=1;c['supported_joint']+=joint;c['supported_function']+=op==r['operation'];c['over_rejection']+=raw_negative
   gold=set(r['arguments'].items());hyp={(k,v) for k,v in args.items() if k in {'task','when'}} if op in POS else set();c['tp']+=len(gold&hyp);c['fp']+=len(hyp-gold);c['fn']+=len(gold-hyp)
   for field in ['task','when']:
    c[field+'_exact']+=(field in args)==(field in r['arguments']) and args.get(field)==r['arguments'].get(field);c[field+'_present_n']+=field in r['arguments'];c[field+'_present_correct']+=field in r['arguments'] and args.get(field)==r['arguments'][field]
  elif r['operation']=='unsupported_request':c['unsupported_n']+=1;c['unsupported_success']+=joint;c['false_activation']+=raw_positive;c['accepted_false_activation']+=ok and op in POS
  else:c['clarification_n']+=1;c['clarification_success']+=joint
 return dict(c),correct

def main():
 primary=read(R/'paired-result.json');allrows=read(R/'data/comparison-tokens.json');reports={};corrects={}
 for condition in ['A','B','S','O','C']:
  rows=[r for r in allrows if r['operation'] in POS] if condition=='O' else allrows;ps=[read(R/f'predictions/{condition}/comparison/{i:04d}.json') for i in range(len(rows))];assert len({p['source_id'] for p in ps})==len(rows)
  for r,p in zip(rows,ps):assert r['source_id']==p['source_id'] and r['prompt_sha256'][p['variant']]==p['prompt_sha256']
  c,values=counts(rows,ps)
  for k,v in c.items():assert primary['conditions'][condition].get(k,0)==v,(condition,k,v,primary['conditions'][condition].get(k))
  for operation in {r['operation'] for r in rows}:
   subset=[(r,p) for r,p in zip(rows,ps) if r['operation']==operation];sc,_=counts([r for r,p in subset],[p for r,p in subset])
   for k,v in sc.items():assert primary['conditions'][condition]['per_operation'][operation].get(k,0)==v,(condition,operation,k)
  reports[condition]=c;corrects[condition]={r['source_id']:value for r,value in zip(rows,values)}
 rows=[r for r in allrows if r['operation'] in POS];d=np.array([corrects['C'][r['source_id']]-corrects['B'][r['source_id']] for r in rows]);groups=sorted({r['group'] for r in rows});sums=np.array([sum(d[i] for i,r in enumerate(rows) if r['group']==g) for g in groups]);sizes=np.array([sum(r['group']==g for r in rows) for g in groups]);draw=np.random.default_rng(42).integers(0,len(groups),(10000,len(groups)));ci=np.quantile(100*sums[draw].sum(1)/sizes[draw].sum(1),[.025,.975]).tolist();assert np.allclose(ci,primary['comparisons']['C_minus_B']['family_bootstrap95'],rtol=0,atol=0)
 cor=[r['source_id'] for r,v in zip(rows,d) if v==1];reg=[r['source_id'] for r,v in zip(rows,d) if v==-1];assert cor==primary['comparisons']['C_minus_B']['corrections'] and reg==primary['comparisons']['C_minus_B']['regressions']
 out={'status':'verified_all5conditions_and_peroperation_counts_primary_CI','counts':reports,'primary_supported_n':len(rows),'paired95_pp':ci,'corrections':len(cor),'regressions':len(reg),'families':len(groups),'draws':10000,'seed':42};p=R/'independent-score.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()

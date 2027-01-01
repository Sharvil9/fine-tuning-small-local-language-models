"""Independent CPU reproduction from frozen references and saved raw predictions."""
import collections,json,re,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]/'runs/functiongemma-m22'
def read(p):return json.loads(p.read_text())
def parse(raw,finish):
 if finish!='stop':return None
 left='<start_function_call>call:';right='<end_function_call>'
 raw=raw.strip()
 if not raw.startswith(left) or not raw.endswith(right):return None
 payload=raw[len(left):-len(right)]
 if '{' not in payload or not payload.endswith('}'):return None
 op,body=payload.split('{',1);body=body[:-1];args={}
 if not re.fullmatch(r'[a-z_]+',op):return None
 if body:
  pieces=body.split('<escape>')
  # key:,value,(,key:),value,... final empty suffix
  if len(pieces)%2!=1:return None
  for i in range(0,len(pieces)-1,2):
   prefix=pieces[i]
   if i:
    if not prefix.startswith(','):return None
    prefix=prefix[1:]
   if prefix not in {'task:','when:'} or prefix[:-1] in args:return None
   args[prefix[:-1]]=pieces[i+1]
  if pieces[-1] not in {'',','}:return None
 return op,args

def main():
 primary=read(R/'paired-result.json');rows=read(R/'data-v2/comparison.json');step=primary['selected_step'];paths=[R/'predictions/base/comparison',R/f'predictions/adapted-{step}/comparison'];all_preds=[[read(d/f'{i:04d}.json') for i in range(len(rows))] for d in paths]
 results=[];corrects=[]
 for predictions in all_preds:
  c=collections.Counter();correct=[];per=collections.defaultdict(lambda:collections.Counter())
  assert len({p['source_id'] for p in predictions})==300
  for row,p in zip(rows,predictions):
   assert row['source_id']==p['source_id'] and row['prompt_ids']==p['prompt_ids']
   parsed=parse(p['raw'],p['finish']);op,args=parsed if parsed else (None,{})
   valid=parsed is not None and op in ['draft_reminder','find_reminders','preview_removal'] and all(v.strip() and v in row['text'] for v in args.values()) and (op=='find_reminders' or bool(args.get('task','').strip()))
   truth=set(row['arguments'].items());hyp=set(args.items());joint=bool(valid and op==row['operation'] and truth==hyp);correct.append(int(joint))
   for counter in [c,per[row['operation']]]:
    counter['n']+=1;counter['syntax']+=parsed is not None;counter['valid']+=valid;counter['function']+=op==row['operation'];counter['joint']+=joint;counter['tp']+=len(truth&hyp);counter['fp']+=len(hyp-truth);counter['fn']+=len(truth-hyp)
  results.append({'counts':dict(c),'per_operation':{k:dict(v) for k,v in per.items()}});corrects.append(correct)
 for expected,actual in zip([primary['base'],primary['adapted']],results):
  for k,v in actual['counts'].items():assert expected.get(k,0)==v,(k,v,expected.get(k))
  for op,c in actual['per_operation'].items():
   for k,v in c.items():assert expected['per_operation'][op].get(k,0)==v
 for a,b in zip(*all_preds):assert a['prompt_ids']==b['prompt_ids'] and a['generation']==b['generation'] and a['model_revision']==b['model_revision']
 differences=np.array(corrects[1])-np.array(corrects[0]);groups=sorted({r['group'] for r in rows});sums=np.array([differences[[i for i,r in enumerate(rows) if r['group']==g]].sum() for g in groups]);counts=np.array([sum(r['group']==g for r in rows) for g in groups]);rng=np.random.default_rng(42);draws=rng.integers(0,len(groups),(10000,len(groups)));ci=np.quantile(100*sums[draws].sum(1)/counts[draws].sum(1),[.025,.975]).tolist();assert np.allclose(ci,primary['paired95_family_bootstrap_pp'],atol=0,rtol=0)
 cor=[r['source_id'] for r,d in zip(rows,differences) if d==1];reg=[r['source_id'] for r,d in zip(rows,differences) if d==-1];assert cor==primary['corrections'] and reg==primary['regressions']
 out={'status':'all_counts_and_CI_reproduced','cases':300,'results':results,'corrections':len(cor),'regressions':len(reg),'families':len(groups),'paired95_family_bootstrap_pp':ci,'resampling':'family IDs with replacement; paired cases retained; question-weighted ratio; numpy.default_rng42;10000draws','raw_prediction_sha256':{str(d.relative_to(R)):hashlib.sha256(b''.join((d/f'{i:04d}.json').read_bytes() for i in range(300))).hexdigest() for d in paths}}
 p=R/'independent-score.json';assert not p.exists();p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()

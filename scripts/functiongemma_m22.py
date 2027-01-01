"""Native reminder pilot runner; no external tool execution. Frozen M22 only."""
import argparse,collections,hashlib,json,os,random,re,signal,statistics,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'runs/functiongemma-m22';D=R/'data-v2';P=R/'pilot'
MODEL=Path.home()/'.cache/huggingface/hub/models--google--functiongemma-270m-it/snapshots/39eccb091651513a5dfb56892d3714c1b5b8276c'
OPS=['draft_reminder','find_reminders','preview_removal']
KEYS=['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']
LORA={'fine_tune_type':'lora','num_layers':6,'lora_parameters':{'rank':8,'scale':8.0,'dropout':0.0,'keys':KEYS}}
TOOLS=[{'type':'function','function':{'name':n,'description':d,'parameters':{'type':'object','properties':{'task':{'type':'string','description':'Verbatim task or reminder selector.'},'when':{'type':'string','description':'Verbatim temporal expression; never resolve dates.'}},'required':[] if n=='find_reminders' else ['task']}}} for n,d in zip(OPS,['Draft a reminder, never execute its task.','Find existing reminders without changing them.','Preview removal of matching reminders; never delete.'])]
GEN={'temperature':0.0,'max_tokens':128,'seed':42,'eos_added':['<start_function_response>','<end_of_turn>'],'repetition_penalty':None}
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.pending')
 with tmp.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 assert not p.exists(),str(p);tmp.rename(p)
def read(p):return json.loads(Path(p).read_text())
def event(p,v):
 with Path(p).open('a') as f:f.write(json.dumps(v,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def messages(text):return [{'role':'developer','content':'You are a model that can do function calling with the following functions'},{'role':'user','content':text}]
def tokens(tok,row):
 m=messages(row['text']);ans={'role':'assistant','tool_calls':[{'type':'function','function':{'name':row['operation'],'arguments':row['arguments']}}]}
 prompt=tok.apply_chat_template(m,tools=TOOLS,tokenize=True,return_dict=False,add_generation_prompt=True)
 full=tok.apply_chat_template(m+[ans],tools=TOOLS,tokenize=True,return_dict=False)
 assert full[:len(prompt)]==prompt and len(full)>len(prompt)
 return prompt,full
def native(raw,finish='stop'):
 # Exact one native function call, no commentary, fences, multiple calls or repairs.
 if finish!='stop':return None,'unfinished'
 m=re.fullmatch(r'\s*<start_function_call>call:([a-z_]+)\{(.*?)\}<end_function_call>\s*',raw,re.S)
 if not m:return None,'native_syntax'
 body=m[2];args={}
 while body:
  a=re.match(r'(task|when):<escape>(.*?)<escape>(?:,|$)',body,re.S)
  if not a or a[1] in args:return None,'argument_syntax'
  args[a[1]]=a[2];body=body[a.end():]
 return {'operation':m[1],'arguments':args},None
def validate(call,text):
 if call is None:return ['unparsed']
 errors=[]
 if call['operation'] not in OPS:errors.append('unknown_function')
 a=call['arguments']
 if call['operation'] in {'draft_reminder','preview_removal'} and not a.get('task','').strip():errors.append('missing_task')
 for k,v in a.items():
  if k not in {'task','when'}:errors.append('unknown_argument')
  if not v.strip() or v not in text:errors.append('ungrounded_value')
 return errors
def metrics(rows,preds):
 out=collections.Counter();by={op:collections.Counter() for op in OPS}
 for row,p in zip(rows,preds):
  assert row['source_id']==p['source_id'];call,err=native(p.get('raw',''),p.get('finish','error'));errors=validate(call,row['text'])
  ref=set(row['arguments'].items());hyp=set(call['arguments'].items()) if call else set();correct=bool(call and call['operation']==row['operation']);joint=bool(correct and hyp==ref and not errors)
  for c in [out,by[row['operation']]]:
   c['n']+=1;c['syntax']+=call is not None;c['valid']+=not errors;c['function']+=correct;c['joint']+=joint;c['tp']+=len(ref&hyp);c['fp']+=len(hyp-ref);c['fn']+=len(ref-hyp);c['ungrounded']+=errors.count('ungrounded_value')
  if err:out['failure_'+err]+=1
 def finish(c):
  c=dict(c);c['semantic_accuracy']=c.get('joint',0)/c['n'];c['function_accuracy']=c.get('function',0)/c['n'];c['syntax_validity']=c.get('syntax',0)/c['n'];c['precision']=c.get('tp',0)/max(1,c.get('tp',0)+c.get('fp',0));c['recall']=c.get('tp',0)/max(1,c.get('tp',0)+c.get('fn',0));c['f1']=2*c['precision']*c['recall']/max(1e-12,c['precision']+c['recall']);return c
 return {**finish(out),'per_operation':{k:finish(v) for k,v in by.items()}}
def load_model(adapter=None,fresh=False):
 import mlx.core as mx
 from mlx_lm import load
 from mlx.utils import tree_flatten
 from mlx_lm.tuner.utils import linear_to_lora_layers
 from smoke_functiongemma_m22 import freeze_lora_only
 mx.set_memory_limit(12*1024**3);mx.random.seed(42)
 model,tok=load(str(MODEL),adapter_path=str(adapter) if adapter else None,lazy=False,trust_remote_code=False,tokenizer_config={'local_files_only':True})
 if fresh:
  assert adapter is None;model.freeze();linear_to_lora_layers(model,6,LORA['lora_parameters'])
 if adapter or fresh:
  names={k for k,v in tree_flatten(model.parameters()) if k.endswith(('.lora_a','.lora_b'))};trainable=freeze_lora_only(model,names)
  assert len(trainable)==84 and sum(v.size for v in trainable.values())==632832
  if adapter:
   saved=mx.load(str(Path(adapter)/'adapters.safetensors'));assert set(saved)==set(trainable)
   assert all(bool(mx.all(trainable[k]==v).item()) for k,v in saved.items())
 for token in GEN['eos_added']:tok.add_eos_token(token)
 return model,tok
def prediction(model,tok,row,adapter):
 import mlx.core as mx
 from mlx_lm import stream_generate
 from mlx_lm.sample_utils import make_sampler
 prompt=tok.apply_chat_template(messages(row['text']),tools=TOOLS,tokenize=True,return_dict=False,add_generation_prompt=True)
 start=time.monotonic();raw='';mx.random.seed(42)
 for response in stream_generate(model,tok,prompt=prompt,max_tokens=GEN['max_tokens'],sampler=make_sampler(temp=0.0)):
  assert bool(mx.all(mx.isfinite(response.logprobs)).item()),'Nonfinite logits'
  raw+=response.text
 return {'source_id':row['source_id'],'raw':raw,'prompt_ids':prompt,'generation':GEN,'model_revision':MODEL.name,'adapter_sha256':sha(Path(adapter)/'adapters.safetensors') if adapter else None,'finish':response.finish_reason,'generation_tokens':response.generation_tokens,'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()}
def freeze():
 assert read(R/'continuation/fresh-reload.json')['status']=='passed'
 assert not (D/'manifest.json').exists()
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 pool=read(D/'pool.json');review_ids={x['source_id'] for x in read(D/'review.json')};pool=[x for x in pool if x['source_id'] not in review_ids]
 rng=random.Random(42);splits={'train':[],'selection':[],'comparison':[]};used=set()
 for op,mult in zip(OPS,[2,1,1]):
  groups=collections.defaultdict(list)
  for row in pool:
   if row['operation']==op:groups[row['group']].append(row)
  names=sorted(groups);rng.shuffle(names)
  for split,count in [('selection',25*mult),('comparison',75*mult),('train',375*mult)]:
   added=[]
   while len(added)<count:
    group=names.pop();assert group not in used;used.add(group);items=groups[group];rng.shuffle(items);added.extend(items[:count-len(added)])
   splits[split].extend(added)
 lengths={};prompt_hashes={}
 for split,rows in splits.items():
  rng.shuffle(rows);lengths[split]=[];prompt_hashes[split]={}
  for row in rows:
   p,f=tokens(tok,row);lengths[split].append(len(f));row['prompt_ids']=p;row['full_ids']=f;prompt_hashes[split][row['source_id']]=hashlib.sha256(json.dumps(p).encode()).hexdigest()
  write(D/(split+'.json'),rows)
 assert all(not ({r['group'] for r in splits[a]} & {r['group'] for r in splits[b]}) for a,b in [('train','selection'),('train','comparison'),('selection','comparison')])
 cap=max(max(x) for x in lengths.values())
 manifest={'seed':42,'model_revision':MODEL.name,'model_sha256':'af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b','tools':TOOLS,'generation':GEN,'sequence_cap':cap,'counts':{s:len(v) for s,v in splits.items()},'full_token_lengths':{s:{'min':min(v),'max':max(v),'median':statistics.median(v)} for s,v in lengths.items()},'files_sha256':{s:sha(D/(s+'.json')) for s in splits},'group_disjoint':True,'reviewed_cases_excluded':sorted(review_ids),'source_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'scripts/prepare_functiongemma_m22.py',ROOT/'scripts/smoke_functiongemma_m22.py']},'scoring':'native-one-call-v1; strict function and exact case-sensitive grounded field/value set; no repairs; invalid/unfinished remain denominator','selection_rule':'max semantic joint; ties function accuracy then argumentF1 then earliest step. Preserve best trained even if not promoted.','success':{'semantic_gain_pp_min':5,'paired95_lower_above_zero':True,'syntax_regression_pp_max':2,'per_operation_regression_pp_max':10},'bootstrap':{'unit':'masked-source-template family','paired':True,'draws':10000,'seed':42},'training':{'batch_size':1,'max_updates':1500,'max_seconds':7200,'learning_rate':5e-5,'optimizer':'Adam','betas':[.9,.999],'epsilon':1e-8,'bias_correction':True,'gradient_clip':1,'checkpoint_every':250,'activation_checkpointing':False,'lora':LORA,'completion_only':True,'truncation':False},'recovery':'Only resume at exact durable cursor matching all completed updates. Never replay tail. Inspect process/logs first; no automatic second pilot.'}
 write(D/'manifest.json',manifest);print(json.dumps({k:manifest[k] for k in ['counts','sequence_cap','full_token_lengths','group_disjoint']}))
def check_manifest():
 m=read(D/'manifest.json');assert m['tools']==TOOLS and m['generation']==GEN
 for split,h in m['files_sha256'].items():assert sha(D/(split+'.json'))==h
 for name,h in m['source_sha256'].items():assert sha(ROOT/'scripts'/name)==h,'Frozen source changed: '+name
 return m
def benchmark(split,adapter=None,label=None):
 check_manifest();rows=read(D/(split+'.json'));out=R/'predictions'/(label or 'base')/split;out.mkdir(parents=True,exist_ok=True)
 model,tok=load_model(adapter);preds=[]
 for i,row in enumerate(rows):
  path=out/(str(i).zfill(4)+'.json')
  if path.exists():p=read(path);assert p['source_id']==row['source_id'] and p['prompt_ids']==row['prompt_ids']
  else:
   p=prediction(model,tok,row,adapter);assert p['prompt_ids']==row['prompt_ids'];write(path,p)
  preds.append(p)
  if (i+1)%25==0:print(f'{label or "base"}/{split} {i+1}/{len(rows)}',flush=True)
 result=metrics(rows,preds)
 if not (out/'summary.json').exists():write(out/'summary.json',result)
 print(json.dumps(result),flush=True);return result
def cp_save(model,opt,step,elapsed,frozen,initial):
 import mlx.core as mx
 from mlx.utils import tree_flatten
 allp=dict(tree_flatten(model.parameters()));assert all(bool(mx.all(allp[k]==v).item()) for k,v in frozen.items())
 trainable=dict(tree_flatten(model.trainable_parameters()));assert set(trainable)==set(initial)
 cp=P/'checkpoints'/f'step-{step:04d}';pending=cp.with_name(cp.name+'.pending');pending.mkdir(parents=True)
 mx.save_safetensors(str(pending/'adapters.safetensors'),trainable);mx.save_safetensors(str(pending/'optimizer.safetensors'),dict(tree_flatten(opt.state)));mx.save_safetensors(str(pending/'rng.safetensors'),{str(i):v for i,v in enumerate(mx.random.state)})
 write(pending/'adapter_config.json',LORA);write(pending/'state.json',{'completed_updates':step,'consumed_examples':step,'elapsed_training_seconds':elapsed,'manifest_sha256':sha(D/'manifest.json'),'order_sha256':sha(D/'train.json'),'changed_tensors':sum(not bool(mx.all(trainable[k]==v).item()) for k,v in initial.items())})
 for f in pending.iterdir():
  with f.open('rb') as h:os.fsync(h.fileno())
 pending.rename(cp);fd=os.open(cp.parent,os.O_RDONLY);os.fsync(fd);os.close(fd);return cp
def train():
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as optim
 from mlx.utils import tree_flatten,tree_map
 from mlx_lm.tuner.trainer import default_loss
 from smoke_functiongemma_m22 import finite
 m=check_manifest();P.mkdir(exist_ok=False);write(P/'launch-plan.json',{'objective':'one fresh-base1500-example pass, semantic selection each250','configuration':m['training'],'manifest_sha256':sha(D/'manifest.json'),'failure':'stop nonfinite/mask/boundary/truncation/integrity/resource; no tail replay','recovery':m['recovery']})
 model,tok=load_model(fresh=True);initial=dict(tree_flatten(model.trainable_parameters()));mx.eval(initial);frozen={k:v for k,v in tree_flatten(model.parameters()) if k not in initial};assert len(frozen)==236
 opt=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);opt.init(model.trainable_parameters());gradfn=nn.value_and_grad(model,default_loss)
 rows=read(D/'train.json');selection=read(D/'selection.json');start=time.monotonic();records=[]
 write(P/'initial.json',{'trainable_tensors':len(initial),'trainable_parameters':sum(v.size for v in initial.values()),'fresh_base':True,'smoke_state_used':False,'max_sequence_cap':m['sequence_cap']})
 for step,row in enumerate(rows,1):
  if time.monotonic()-start>=7200:raise RuntimeError('two hour budget')
  assert len(row['full_ids'])<=m['sequence_cap'] and set(dict(tree_flatten(model.trainable_parameters())))==set(initial)
  event(P/'events.jsonl',{'stage':'update_started','step':step,'source_id':row['source_id']});t=time.monotonic();batch=mx.array([row['full_ids']]);lengths=mx.array([[len(row['prompt_ids']),len(row['full_ids'])]])
  (loss,ntok),grad=gradfn(model,batch,lengths);norm=mx.sqrt(sum(mx.sum(g.astype(mx.float32)**2) for _,g in tree_flatten(grad)));mx.eval(loss,norm,grad)
  assert finite(grad) and bool(mx.isfinite(loss).item()) and int(ntok.item())==len(row['full_ids'])-len(row['prompt_ids'])
  grad=tree_map(lambda g:g*mx.minimum(1.,1./(norm+1e-8)),grad);opt.update(model,grad);mx.eval(model.trainable_parameters(),opt.state);assert finite(model.trainable_parameters()) and finite(opt.state)
  assert set(dict(tree_flatten(model.trainable_parameters())))==set(initial)
  event(P/'events.jsonl',{'stage':'update','step':step,'source_id':row['source_id'],'loss':loss.item(),'gradient_norm':norm.item(),'supervised_tokens':ntok.item(),'seconds':time.monotonic()-t,'elapsed':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()})
  mx.clear_cache()
  if step%250==0 or step==len(rows):
   cp=cp_save(model,opt,step,time.monotonic()-start,frozen,initial);pred=[];weighted=0.;total=0
   for j,s in enumerate(selection):
    l,n=default_loss(model,mx.array([s['full_ids']]),mx.array([[len(s['prompt_ids']),len(s['full_ids'])]]));mx.eval(l,n);assert bool(mx.isfinite(l).item());weighted+=float(l.item())*int(n.item());total+=int(n.item())
    value=prediction(model,tok,s,cp);write(cp/'selection'/f'{j:04d}.json',value);pred.append(value)
   score=metrics(selection,pred);score['validation_loss']=weighted/total;score['step']=step;records.append(score);write(cp/'selection.json',score)
   print(json.dumps({'checkpoint':step,'selection':score}),flush=True)
   mx.clear_cache()
 best=max(records,key=lambda s:(s['semantic_accuracy'],s['function_accuracy'],s['f1'],-s['step']));cp=P/'checkpoints'/f"step-{best['step']:04d}"
 assert sha(MODEL/'model.safetensors')==m['model_sha256']
 write(P/'result.json',{'status':'completed_one_pass','updates':len(rows),'unique_source_ids':len({r['source_id'] for r in rows}),'best_trained_step':best['step'],'best_trained_adapter_sha256':sha(cp/'adapters.safetensors'),'final_step':len(rows),'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory(),'selection':records,'best':best});print('TRAIN COMPLETE',flush=True)
def score():
 import numpy as np
 check_manifest();rows=read(D/'comparison.json');result=read(P/'result.json');step=result['best_trained_step'];a_dir=R/'predictions/base/comparison';b_dir=R/f'predictions/adapted-{step}/comparison';a=[read(a_dir/f'{i:04d}.json') for i in range(len(rows))];b=[read(b_dir/f'{i:04d}.json') for i in range(len(rows))]
 ma=metrics(rows,a);mb=metrics(rows,b);cor=[];reg=[];family=collections.defaultdict(list)
 for row,x,y in zip(rows,a,b):
  assert x['prompt_ids']==y['prompt_ids']==row['prompt_ids'] and x['generation']==y['generation']==GEN and x['model_revision']==y['model_revision']==MODEL.name
  assert x['adapter_sha256'] is None and y['adapter_sha256']==result['best_trained_adapter_sha256']
  ca=metrics([row],[x])['joint'];cb=metrics([row],[y])['joint'];family[row['group']].append(cb-ca)
  if cb>ca:cor.append(row['source_id'])
  if cb<ca:reg.append(row['source_id'])
 groups=sorted(family);sums=np.array([sum(family[g]) for g in groups]);counts=np.array([len(family[g]) for g in groups]);rng=np.random.default_rng(42);draw=rng.integers(0,len(groups),size=(10000,len(groups)));boot=100*sums[draw].sum(1)/counts[draw].sum(1);ci=np.quantile(boot,[.025,.975]).tolist();gain=100*(mb['semantic_accuracy']-ma['semantic_accuracy'])
 checks={'gain_5pp':gain>=5,'positive_CI_lower':ci[0]>0,'syntax_guard':100*(mb['syntax_validity']-ma['syntax_validity'])>=-2,'operation_guard':all(100*(mb['per_operation'][o]['semantic_accuracy']-ma['per_operation'][o]['semantic_accuracy'])>=-10 for o in OPS)}
 write(R/'paired-result.json',{'base':ma,'adapted':mb,'gain_pp':gain,'paired95_family_bootstrap_pp':ci,'bootstrap_families':len(groups),'draws':10000,'seed':42,'corrections':cor,'regressions':reg,'checks':checks,'pilot_success':all(checks.values()),'selected_step':step,'adapter_sha256':result['best_trained_adapter_sha256'],'latency':{n:{'median_seconds':statistics.median(p['seconds'] for p in ps),'total_generation_seconds':sum(p['seconds'] for p in ps),'tokens':sum(p['generation_tokens'] for p in ps),'peak_mlx_bytes':max(p['peak_mlx_bytes'] for p in ps)} for n,ps in [('base',a),('adapted',b)]}})
 print(json.dumps(read(R/'paired-result.json')),flush=True)
def main():
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['freeze','benchmark','train','score','demo']);a.add_argument('--split',default='comparison');a.add_argument('--adapter');a.add_argument('--label');a.add_argument('--text');args=a.parse_args()
 if args.phase=='freeze':freeze()
 elif args.phase=='benchmark':benchmark(args.split,args.adapter,args.label)
 elif args.phase=='train':train()
 elif args.phase=='score':score()
 else:
  assert args.text;model,tok=load_model(args.adapter);p=prediction(model,tok,{'text':args.text,'source_id':'owner-live-demo'},args.adapter);call,error=native(p['raw'],p['finish']);print(json.dumps({**p,'parsed':call,'parse_error':error,'validation':validate(call,args.text),'missing_scheduling_information':bool(call and call['operation']=='draft_reminder' and not call['arguments'].get('when')),'effects':'none; interpretation only'},indent=2))
if __name__=='__main__':main()

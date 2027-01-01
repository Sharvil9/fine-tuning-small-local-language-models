"""M23 native reminder experiment. One registered pass; no application effects."""
import argparse,collections,hashlib,json,os,random,re,shutil,statistics,time
from pathlib import Path
import functiongemma_m22 as old
ROOT=old.ROOT;MODEL=old.MODEL;GEN=old.GEN;LORA=old.LORA
R=ROOT/'runs/functiongemma-m23';D=R/'data';P=R/'pilot';M22=ROOT/'runs/functiongemma-m22/pilot/checkpoints/step-1500'
POS=['draft_reminder','find_reminders','preview_removal'];NEG=['request_clarification','unsupported_request'];OPS=POS+NEG
read,write,event,sha=old.read,old.write,old.event,old.sha
TOOLS=json.loads(json.dumps(old.TOOLS))+[
 {'type':'function','function':{'name':'request_clarification','description':'Ask for an essential missing or ambiguous reminder task, selector or operation. A terse search needs no task. Never execute.','parameters':{'type':'object','properties':{'field':{'type':'string','enum':['task','operation'],'description':'task for missing/unclear task or deletion selector; operation for conflicting or multiple supported operations.'}},'required':['field']}}},
 {'type':'function','function':{'name':'unsupported_request','description':'Decline unrelated actions, reminder updates, recurrence, alarms/timers, bulk deletion and negated creation requests. No external actions.','parameters':{'type':'object','properties':{},'required':[]}}}]
DEVELOPER='You are a model that can do function calling with the following functions'
STRONG=DEVELOPER+'\nInterpret exactly one personal reminder operation. Draft means a new reminder, search means inspect existing reminders (even with no filters), removal means a preview for an explicit task. Copy task and when exactly from the request, preserving case, wording and attached temporal prepositions; never paraphrase or resolve dates. task is the activity/selector, when is its scheduling/filter expression. A task-only draft is allowed. Request clarification for a missing task or ambiguous deletion selector, or for multiple/conflicting supported operations. Return unsupported_request for device control, media, weather, model questions, timers, alarms, reminder changes/recurrence, bulk deletion and explicit negation of creation. Cancel an identified existing reminder is removal, not negated creation. Return one native call and nothing else.'
CONDITIONS={'A':('common',None),'B':('common',M22),'S':('strong',None),'O':('original',M22),'C':('common','selected')}
def schema(variant):return old.TOOLS if variant=='original' else TOOLS
def messages(text,variant='common'):return [{'role':'developer','content':STRONG if variant=='strong' else DEVELOPER},{'role':'user','content':text}]
def prompt(tok,text,variant='common'):return tok.apply_chat_template(messages(text,variant),tools=schema(variant),tokenize=True,return_dict=False,add_generation_prompt=True)
def encode(tok,row):
 p=prompt(tok,row['text']);a={'role':'assistant','tool_calls':[{'type':'function','function':{'name':row['operation'],'arguments':row['arguments']}}]}
 f=tok.apply_chat_template(messages(row['text'])+[a],tools=TOOLS,tokenize=True,return_dict=False);assert f[:len(p)]==p
 completion=tok.decode(f[len(p):],skip_special_tokens=False);assert row['operation'] in completion and '<end_function_call>' in completion
 assert all(v in completion for v in row['arguments'].values());return p,f

def native(raw,finish='stop'):
 if finish!='stop':return None,'unfinished'
 if raw.count('<start_function_call>')!=1 or raw.count('<end_function_call>')!=1:return None,'call_count'
 text=raw.strip();prefix='<start_function_call>call:';suffix='<end_function_call>'
 if not text.startswith(prefix) or not text.endswith(suffix):return None,'native_syntax'
 body=text[len(prefix):-len(suffix)]
 if '{' not in body or not body.endswith('}'):return None,'native_syntax'
 op,body=body.split('{',1);body=body[:-1];args={}
 if not re.fullmatch('[a-z_]+',op):return None,'function_syntax'
 while body:
  match=re.match(r'([a-z_]+):<escape>',body)
  if not match or match[1] in args:return None,'argument_syntax'
  k=match[1];rest=body[match.end():];end=rest.find('<escape>')
  if end<0:return None,'argument_syntax'
  args[k]=rest[:end];body=rest[end+len('<escape>'):]
  if body:
   if not body.startswith(',') or body==',':return None,'argument_syntax'
   body=body[1:]
 return {'operation':op,'arguments':args},None

def validate(call,text,variant='common'):
 if not call:return ['unparsed']
 op,args=call['operation'],call['arguments'];errors=[]
 if op not in (POS if variant=='original' else OPS):return ['unknown_function']
 allowed={'task','when'} if op in POS else {'field'} if op=='request_clarification' else set()
 if set(args)-allowed:errors.append('extra_field')
 if op in ['draft_reminder','preview_removal'] and not args.get('task','').strip():errors.append('missing_task')
 if op in POS:
  for k,v in args.items():
   if k in {'task','when'} and (not v.strip() or v not in text):errors.append('ungrounded_value')
 if op=='request_clarification' and args.get('field') not in {'task','operation'}:errors.append('invalid_clarification_field')
 return errors

def exact(row,p):
 call,_=native(p.get('raw',''),p.get('finish','error'))
 return int(bool(call and not validate(call,row['text']) and call['operation']==row['operation'] and call['arguments']==row['arguments']))

def metrics(rows,preds):
 c=collections.Counter();per=collections.defaultdict(collections.Counter);origins=collections.defaultdict(collections.Counter)
 for row,p in zip(rows,preds):
  assert row['source_id']==p['source_id'];call,err=native(p.get('raw',''),p.get('finish','error'));op=call['operation'] if call else None;args=call['arguments'] if call else {};valid=bool(call and not validate(call,row['text'],p.get('variant','common')));correct=exact(row,p);supported=row['operation'] in POS
  raw_supported=any('<start_function_call>call:'+name+'{' in p.get('raw','') for name in POS);raw_negative=any('<start_function_call>call:'+name+'{' in p.get('raw','') for name in NEG)
  for counter in [c,per[row['operation']],origins[row['source_kind']]]:
   counter['n']+=1;counter['joint']+=correct;counter['function']+=op==row['operation'];counter['syntax']+=call is not None;counter['valid']+=valid
   counter['raw_supported_call']+=raw_supported;counter['accepted_supported_call']+=valid and op in POS;counter['correct_accepted_supported_call']+=supported and correct
   if supported:
    counter['supported_n']+=1;counter['supported_joint']+=correct;counter['supported_function']+=op==row['operation'];counter['over_rejection']+=raw_negative
    ref=set(row['arguments'].items());hyp={(k,v) for k,v in args.items() if k in {'task','when'}} if op in POS else set();counter['tp']+=len(ref&hyp);counter['fp']+=len(hyp-ref);counter['fn']+=len(ref-hyp)
    for field in ['task','when']:
     counter[field+'_exact']+=(field in args)==(field in row['arguments']) and args.get(field)==row['arguments'].get(field)
     counter[field+'_present_n']+=field in row['arguments'];counter[field+'_present_correct']+=field in row['arguments'] and args.get(field)==row['arguments'][field]
   elif row['operation']=='unsupported_request':
    counter['unsupported_n']+=1;counter['unsupported_success']+=correct;counter['false_activation']+=raw_supported;counter['accepted_false_activation']+=valid and op in POS
   else:counter['clarification_n']+=1;counter['clarification_success']+=correct
   if err:counter['failure_'+err]+=1
 def finish(v):
  out=dict(v)
  for num,den,name in [('joint','n','outcome_accuracy'),('function','n','function_accuracy'),('syntax','n','syntax_acceptance'),('valid','n','structural_acceptance'),('supported_joint','supported_n','supported_accuracy'),('supported_function','supported_n','supported_function_accuracy'),('over_rejection','supported_n','supported_over_rejection'),('false_activation','unsupported_n','unsupported_false_activation'),('accepted_false_activation','unsupported_n','validator_accepted_false_activation'),('unsupported_success','unsupported_n','unsupported_success_rate'),('clarification_success','clarification_n','clarification_success_rate'),('correct_accepted_supported_call','accepted_supported_call','correctness_among_accepted_supported_calls'),('task_exact','supported_n','task_accuracy'),('when_exact','supported_n','temporal_accuracy'),('task_present_correct','task_present_n','task_present_accuracy'),('when_present_correct','when_present_n','temporal_present_accuracy')]:out[name]=v[num]/v[den] if v[den] else None
  out['argument_precision']=v['tp']/max(1,v['tp']+v['fp']);out['argument_recall']=v['tp']/max(1,v['tp']+v['fn']);out['argument_f1']=2*v['tp']/max(1,2*v['tp']+v['fp']+v['fn']);return out
 return {**finish(c),'per_operation':{k:finish(v) for k,v in per.items()},'per_origin':{k:finish(v) for k,v in origins.items()}}

def selection_score(s):return s['supported_accuracy']-.30*s['unsupported_false_activation']+.20*s['clarification_success_rate']-.10*s['supported_over_rejection']
def load_model(adapter=None,fresh=False):return old.load_model(adapter,fresh)
def predict(model,tok,row,condition,adapter=None,variant='common'):
 import mlx.core as mx
 from mlx_lm import stream_generate
 from mlx_lm.sample_utils import make_sampler
 ids=prompt(tok,row['text'],variant);start=time.monotonic();raw='';mx.random.seed(42)
 for response in stream_generate(model,tok,prompt=ids,max_tokens=128,sampler=make_sampler(temp=0.0)):
  assert bool(mx.all(mx.isfinite(response.logprobs)).item()),'nonfinite_logits';raw+=response.text
 return {'source_id':row['source_id'],'raw':raw,'finish':response.finish_reason,'prompt_ids':ids,'prompt_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'variant':variant,'generation':GEN,'condition':condition,'model_revision':MODEL.name,'adapter_sha256':sha(Path(adapter)/'adapters.safetensors') if adapter else None,'generation_tokens':response.generation_tokens,'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()}
def freeze():
 from transformers import AutoTokenizer
 assert not (R/'manifest.json').exists();tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True);lengths={};hashes={}
 for split in ['train','selection','comparison']:
  rows=read(D/(split+'.json'));lengths[split]=[]
  for row in rows:
   ids,full=encode(tok,row);row['prompt_ids']=ids;row['full_ids']=full;lengths[split].append(len(full));row['prompt_sha256']={v:hashlib.sha256(json.dumps(prompt(tok,row['text'],v)).encode()).hexdigest() for v in ['common','strong','original']}
  path=D/(split+'-tokens.json');write(path,rows);hashes[split]=sha(path)
 schedule=list(range(500,len(read(D/'train.json'))+1,500));n=len(read(D/'train.json'))
 if not schedule or schedule[-1]!=n:schedule.append(n)
 manifest={'model_revision':MODEL.name,'model_sha256':'af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b','M22_adapter_sha256':'533e1cf86d9c6e4345ece16dcd390e17630abd9d97b4a1c0f5d1ba8b60433f5c','tools':TOOLS,'original_tools':old.TOOLS,'developer':DEVELOPER,'strong_developer':STRONG,'generation':GEN,'tokenized_sha256':hashes,'sequence_cap':max(max(v) for v in lengths.values()),'lengths':{s:{'min':min(v),'max':max(v),'median':statistics.median(v)} for s,v in lengths.items()},'preparation':read(D/'preparation.json'),'training':{'rank':8,'direct_scale':8,'dropout':0,'layers':6,'target_projections':LORA['lora_parameters']['keys'],'Adam_lr':5e-5,'betas':[.9,.999],'eps':1e-8,'bias_correction':True,'batch_size':1,'gradient_clip':1,'seed':42,'updates':n,'max_updates':4500,'max_seconds':7200,'completion_only':True,'truncation':False,'activation_checkpointing':False,'selection_checkpoints':schedule,'recovery_state_every_update':True,'retain_recovery_generations':2},'selection':'supportedJEM -0.30*rawUnsupportedFalseActivation +0.20*exactClarificationSuccess -0.10*rawSupportedOverRejection; fractions; ties supportedfunctionacc, supportedargumentF1, earlieststep','success':{'gain_pp_min':8,'paired_lower_above_zero':True,'argument_f1_improves':True,'supported_function_regression_pp_max':2,'supported_accuracy_target':.8,'syntax_target':.98,'false_activation_target':.05,'clarification_target':.85,'over_rejection_target':.05},'bootstrap':{'unit':'source masked template or authored generation family','draws':10000,'seed':42,'paired':True},'scoring':'m23-native-v1; exactlyone nativecall; exactoperation+verbatim/canonicalargumentset; invalid failures; no boundary normalization','source_sha256':{p.name:sha(p) for p in [Path(__file__),ROOT/'scripts/prepare_functiongemma_m23.py',ROOT/'scripts/smoke_functiongemma_m22.py',ROOT/'scripts/functiongemma_m22.py']},'synthetic_spec_sha256':sha(R/'synthetic-spec.json'),'recovery':'Inspect PIDs/ledger/latest state; never duplicate process or replay ambiguous spent updates. Resume only exact complete durable cursor; no second run.'}
 write(R/'manifest.json',manifest);print(json.dumps({'sequence_cap':manifest['sequence_cap'],'lengths':manifest['lengths'],'training_updates':n,'selection_checkpoints':schedule}))
def check():
 m=read(R/'manifest.json');assert m['tools']==TOOLS and m['generation']==GEN and m['strong_developer']==STRONG
 for s,h in m['tokenized_sha256'].items():assert sha(D/(s+'-tokens.json'))==h
 for name,h in m['source_sha256'].items():assert sha(ROOT/'scripts'/name)==h,name
 assert sha(M22/'adapters.safetensors')==m['M22_adapter_sha256'];return m

def benchmark(condition,split='comparison'):
 check();variant,adapter=CONDITIONS[condition]
 if adapter=='selected':adapter=P/'checkpoints'/f"step-{read(P/'result.json')['selected_step']:05d}"
 rows=read(D/(split+'-tokens.json'))
 if variant=='original':rows=[r for r in rows if r['operation'] in POS]
 out=R/'predictions'/condition/split;out.mkdir(parents=True,exist_ok=True);model,tok=load_model(adapter);ps=[]
 for i,row in enumerate(rows):
  path=out/f'{i:04d}.json'
  if path.exists():p=read(path);assert p['source_id']==row['source_id']
  else:p=predict(model,tok,row,condition,adapter,variant);write(path,p)
  assert p['prompt_sha256']==row['prompt_sha256'][variant];ps.append(p)
  if (i+1)%50==0:print(f'{condition}/{split}:{i+1}/{len(rows)}',flush=True)
 score=metrics(rows,ps);write(out/'summary.json',score);print('benchmark completed',condition,split,flush=True)

def checkpoint(model,opt,step,elapsed,initial,frozen,archive=False):
 import mlx.core as mx
 from mlx.utils import tree_flatten
 params=dict(tree_flatten(model.trainable_parameters()));assert set(params)==set(initial) and len(params)==84
 if archive:
  allp=dict(tree_flatten(model.parameters()));assert all(bool(mx.all(allp[k]==v).item()) for k,v in frozen.items())
 base=P/'recovery';base.mkdir(exist_ok=True);final=base/f'step-{step:05d}';pending=base/f'.pending-{step:05d}';pending.mkdir()
 mx.save_safetensors(str(pending/'adapters.safetensors'),params);mx.save_safetensors(str(pending/'optimizer.safetensors'),dict(tree_flatten(opt.state)));mx.save_safetensors(str(pending/'rng.safetensors'),{str(i):v for i,v in enumerate(mx.random.state)})
 write(pending/'adapter_config.json',LORA);write(pending/'state.json',{'completed_updates':step,'cursor':step,'elapsed_seconds':elapsed,'manifest_sha256':sha(R/'manifest.json'),'changed_tensors':sum(not bool(mx.all(params[k]==v).item()) for k,v in initial.items()),'base_checked':archive})
 for f in pending.iterdir():
  with f.open('rb') as handle:os.fsync(handle.fileno())
 pending.rename(final);fd=os.open(base,os.O_RDONLY);os.fsync(fd);os.close(fd)
 if archive:
  dst=P/'checkpoints'/f'step-{step:05d}';tmp=dst.with_name('.pending-'+dst.name);shutil.copytree(final,tmp)
  for f in tmp.iterdir():
   with f.open('rb') as handle:os.fsync(handle.fileno())
  tmp.rename(dst);fd=os.open(dst.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
 prior=sorted(base.glob('step-*'))
 for obsolete in prior[:-2]:
  assert obsolete.parent==P/'recovery' and obsolete.name.startswith('step-');shutil.rmtree(obsolete)
 return final


def verify_recovery_ledger(events,cursor,rows):
 began=[x['step'] for x in events if x['stage']=='update_started'];done=[x for x in events if x['stage']=='update']
 assert max(began,default=0)<=cursor, 'Unrecoverable attempted tail: do not replay'
 assert [x['step'] for x in done]==list(range(1,len(done)+1))
 assert [x['source_id'] for x in done]==[x['source_id'] for x in rows[:len(done)]]
 assert len(done) in {cursor,cursor-1}, 'Checkpoint/ledger mismatch'
 return len(done)==cursor-1

def train(resume=False):
 import mlx.core as mx
 import mlx.nn as nn
 import mlx.optimizers as optim
 from mlx.utils import tree_flatten,tree_unflatten,tree_map
 from mlx_lm.tuner.trainer import default_loss
 from smoke_functiongemma_m22 import finite,freeze_lora_only
 m=check();rows=read(D/'train-tokens.json');selection=read(D/'selection-tokens.json');start=time.monotonic();cursor=0;elapsed_before=0.;selection_records=[]
 if resume:
  assert P.exists();states=sorted((P/'recovery').glob('step-*'));cp=states[-1];state=read(cp/'state.json');cursor=state['cursor'];elapsed_before=state['elapsed_seconds'];assert state['manifest_sha256']==sha(R/'manifest.json')
  events=[json.loads(x) for x in (P/'events.jsonl').read_text().splitlines()];reconcile=verify_recovery_ledger(events,cursor,rows)
  model,tok=load_model(cp);names={k:v for k,v in tree_flatten(model.trainable_parameters())};freeze_lora_only(model,names)
  if reconcile:event(P/'events.jsonl',{'stage':'update','step':cursor,'source_id':rows[cursor-1]['source_id'],'reconciled_from_atomic_state':True})
  selection_records=[read(p) for p in sorted((P/'checkpoints').glob('*/selection.json'))]
 else:
  P.mkdir(exist_ok=False);(P/'checkpoints').mkdir();write(P/'plan.json',{'manifest_sha256':sha(R/'manifest.json'),'configuration':m['training'],'recovery':m['recovery'],'failure':'nonfinite/base mutation/scope/truncation/corruption/resource; no automatic retries'});model,tok=load_model(fresh=True)
 initial=dict(tree_flatten(model.trainable_parameters()));mx.eval(initial);assert len(initial)==84 and sum(v.size for v in initial.values())==632832
 frozen={k:v for k,v in tree_flatten(model.parameters()) if k not in initial};assert len(frozen)==236
 opt=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);opt.init(model.trainable_parameters())
 if resume:
  saved=mx.load(str(cp/'optimizer.safetensors'));opt.state=tree_unflatten(list(saved.items()));mx.eval(opt.state);assert all(bool(mx.all(dict(tree_flatten(opt.state))[k]==v).item()) for k,v in saved.items());assert int(opt.state['step'].item())==cursor
  rng=mx.load(str(cp/'rng.safetensors'));mx.random.state=[rng[str(i)] for i in range(len(rng))]
 else:write(P/'initial.json',{'fresh_base':True,'fresh_LoRA_and_Adam':True,'M22_or_smoke_initialized':False,'trainable_tensors':84,'trainable_parameters':632832,'LoRA_B_all_zero':all(bool(mx.all(v==0).item()) for k,v in initial.items() if k.endswith('lora_b'))})
 gradfn=nn.value_and_grad(model,default_loss)
 for step in range(cursor+1,len(rows)+1):
  row=rows[step-1];elapsed=elapsed_before+time.monotonic()-start;assert elapsed<7200 and step<=4500
  assert len(row['full_ids'])<=m['sequence_cap'] and set(dict(tree_flatten(model.trainable_parameters())))==set(initial)
  event(P/'events.jsonl',{'stage':'update_started','step':step,'source_id':row['source_id']});t=time.monotonic()
  (loss,ntok),grad=gradfn(model,mx.array([row['full_ids']]),mx.array([[len(row['prompt_ids']),len(row['full_ids'])]]));norm=mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for _,v in tree_flatten(grad)));mx.eval(loss,norm,grad);assert finite(grad) and bool(mx.isfinite(loss).item()) and int(ntok.item())==len(row['full_ids'])-len(row['prompt_ids'])
  grad=tree_map(lambda g:g*mx.minimum(1.,1./(norm+1e-8)),grad);opt.update(model,grad);mx.eval(model.trainable_parameters(),opt.state);assert finite(model.trainable_parameters()) and finite(opt.state)
  archival=step in m['training']['selection_checkpoints'];checkpoint(model,opt,step,elapsed_before+time.monotonic()-start,initial,frozen,archival)
  event(P/'events.jsonl',{'stage':'update','step':step,'source_id':row['source_id'],'loss':loss.item(),'gradient_norm':norm.item(),'supervised_tokens':int(ntok.item()),'seconds':time.monotonic()-t,'elapsed':elapsed_before+time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()});mx.clear_cache()
  if archival:
   cp=P/'checkpoints'/f'step-{step:05d}';ps=[];weighted=0.;total=0
   for i,s in enumerate(selection):
    l,n=default_loss(model,mx.array([s['full_ids']]),mx.array([[len(s['prompt_ids']),len(s['full_ids'])]]));mx.eval(l,n);assert bool(mx.isfinite(l).item());weighted+=float(l.item())*int(n.item());total+=int(n.item());pred=predict(model,tok,s,f'checkpoint-{step}',cp);write(cp/'selection'/f'{i:04d}.json',pred);ps.append(pred)
   score=metrics(selection,ps);score['validation_loss']=weighted/total;score['selection_score']=selection_score(score);score['step']=step;write(cp/'selection.json',score);selection_records.append(score);print(json.dumps({'step':step,'selection_score':score['selection_score'],'supported_accuracy':score['supported_accuracy'],'false_activation':score['unsupported_false_activation'],'clarification':score['clarification_success_rate'],'validation_loss':score['validation_loss']}),flush=True);mx.clear_cache()
 best=max(selection_records,key=lambda s:(s['selection_score'],s['supported_function_accuracy'],s['argument_f1'],-s['step']));selected=P/'checkpoints'/f"step-{best['step']:05d}";assert sha(MODEL/'model.safetensors')==m['model_sha256']
 write(P/'result.json',{'status':'completed_one_pass','updates':len(rows),'unique_source_ids':len({x['source_id'] for x in rows}),'selected_step':best['step'],'adapter_sha256':sha(selected/'adapters.safetensors'),'final_step':len(rows),'elapsed_seconds':elapsed_before+time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory(),'selection':selection_records,'selected_score':best['selection_score']});print('TRAIN COMPLETED',flush=True)

def main():
 a=argparse.ArgumentParser();a.add_argument('phase',choices=['freeze','benchmark','train','demo']);a.add_argument('--condition',default='A',choices=list(CONDITIONS));a.add_argument('--split',default='comparison');a.add_argument('--text');a.add_argument('--resume',action='store_true');args=a.parse_args()
 if args.phase=='freeze':freeze()
 elif args.phase=='benchmark':benchmark(args.condition,args.split)
 elif args.phase=='train':train(args.resume)
 else:
  variant,adapter=CONDITIONS[args.condition]
  if adapter=='selected':adapter=P/'checkpoints'/f"step-{read(P/'result.json')['selected_step']:05d}"
  model,tok=load_model(adapter);pred=predict(model,tok,{'source_id':'live-owner-request','text':args.text},args.condition,adapter,variant);call,error=native(pred['raw'],pred['finish']);pred.pop('prompt_ids');print(json.dumps({**pred,'parsed':call,'parse_error':error,'structural_errors':validate(call,args.text,variant),'semantic_correctness':'unscored without independent reference','effects':'none'}))
if __name__=='__main__':main()

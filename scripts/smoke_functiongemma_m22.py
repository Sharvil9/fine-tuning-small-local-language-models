"""M22 genuine compatibility only; five disjoint authored fixtures, never pilot initialization."""
import hashlib,json,os,time,signal
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten,tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.tuner.trainer import default_loss
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/functiongemma-m22/smoke'
MODEL=Path.home()/'.cache/huggingface/hub/models--google--functiongemma-270m-it/snapshots/39eccb091651513a5dfb56892d3714c1b5b8276c'
TOOLS=[{'type':'function','function':{'name':name,'description':desc,'parameters':{'type':'object','properties':{'task':{'type':'string','description':'Verbatim task or reminder selector.'},'when':{'type':'string','description':'Verbatim temporal expression; never resolve dates.'}},'required':[] if name=='find_reminders' else ['task']}}} for name,desc in [('draft_reminder','Draft a reminder, never execute its task.'),('find_reminders','Find existing reminders without changing them.'),('preview_removal','Preview removal of matching reminders; never delete.')]]
FIX=[('Remind me to water basil tomorrow','draft_reminder',{'task':'water basil','when':'tomorrow'}),('Show reminders about laundry','find_reminders',{'task':'laundry'}),('Remove the reminder to call Sam','preview_removal',{'task':'call Sam'}),('Remind me to read notes tonight','draft_reminder',{'task':'read notes','when':'tonight'}),('Find reminders for Monday','find_reminders',{'when':'Monday'})]
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def finite(tree):return all(bool(mx.all(mx.isfinite(v)).item()) for _,v in tree_flatten(tree))
def interrupted(*_):raise InterruptedError('supervisor signal')
def freeze_lora_only(model, expected_names):
 """MLX adapter loading is for inference; restore the training boundary."""
 model.freeze()
 for _,module in model.named_modules():
  if hasattr(module,'lora_a') and hasattr(module,'lora_b'):
   module.unfreeze(keys=['lora_a','lora_b'],recurse=False)
 actual=dict(tree_flatten(model.trainable_parameters()))
 assert set(actual)==set(expected_names), 'Unexpected trainable parameters after reload'
 return actual
def main():
 signal.signal(signal.SIGTERM,interrupted);RUN.mkdir(exist_ok=False)
 save(RUN/'plan.json',{'fixture_origin':'Five author-constructed engineering fixtures, not TOPv2 or evaluation','maximum_updates':5,'reload_after':2,'pilot_must_start_fresh':True,'recovery':'Never restart if any event/result exists. Inspect last durable step; no replay.'})
 start=time.monotonic();before=digest(MODEL/'model.safetensors');assert before=='af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b'
 mx.set_memory_limit(16*1024**3);mx.random.seed(42)
 model,tok=load(str(MODEL),lazy=False,trust_remote_code=False,tokenizer_config={'local_files_only':True,'trust_remote_code':False})
 assert sum(v.size for _,v in tree_flatten(model.parameters()))==268098176
 batches=[]
 for text,name,args in FIX:
  messages=[{'role':'developer','content':'You are a model that can do function calling with the following functions'},{'role':'user','content':text}]
  answer={'role':'assistant','tool_calls':[{'type':'function','function':{'name':name,'arguments':args}}]}
  p=tok.apply_chat_template(messages,tools=TOOLS,tokenize=True,return_dict=False,add_generation_prompt=True)
  full=tok.apply_chat_template(messages+[answer],tools=TOOLS,tokenize=True,return_dict=False)
  assert full[:len(p)]==p and len(full)>len(p)
  batches.append((mx.array([full],dtype=mx.int32),mx.array([[len(p),len(full)]],dtype=mx.int32),len(p),len(full)))
 logits=model(batches[0][0]);mx.eval(logits);assert bool(mx.all(mx.isfinite(logits)).item());base_probe=logits[0,-2].astype(mx.float32)
 model.freeze();linear_to_lora_layers(model,6,{'rank':8,'scale':8.0,'dropout':0.0,'keys':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']})
 initial={k:mx.array(v) for k,v in tree_flatten(model.trainable_parameters())};mx.eval(initial);assert len(initial)==84 and sum(v.size for v in initial.values())==632832
 optimizer=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);optimizer.init(model.trainable_parameters());mx.eval(optimizer.state)
 gradfn=nn.value_and_grad(model,default_loss)
 with (RUN/'events.jsonl').open('x') as log:
  for step,(batch,lengths,offset,total) in enumerate(batches,1):
   assert set(dict(tree_flatten(model.trainable_parameters())))==set(initial), 'Trainable boundary violation'
   log.write(json.dumps({'stage':'update_started','step':step})+'\n');log.flush();os.fsync(log.fileno());t=time.monotonic()
   (loss,ntok),grad=gradfn(model,batch,lengths);norm=mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for _,v in tree_flatten(grad)));mx.eval(loss,norm,grad);assert finite(grad) and bool(mx.isfinite(loss).item())
   assert int(ntok.item())==total-offset
   grad=tree_map(lambda g:g*mx.minimum(1.,1./(norm+1e-8)),grad);optimizer.update(model,grad);mx.eval(model.trainable_parameters(),optimizer.state);assert finite(model.trainable_parameters()) and finite(optimizer.state)
   final_cp=RUN/f'step-{step:02d}';cp=RUN/f'step-{step:02d}.pending';cp.mkdir();mx.save_safetensors(str(cp/'adapters.safetensors'),dict(tree_flatten(model.trainable_parameters())));mx.save_safetensors(str(cp/'optimizer.safetensors'),dict(tree_flatten(optimizer.state)));mx.save_safetensors(str(cp/'rng.safetensors'),{str(i):v for i,v in enumerate(mx.random.state)})
   save(cp/'adapter_config.json',{'fine_tune_type':'lora','num_layers':6,'lora_parameters':{'rank':8,'scale':8.0,'dropout':0.0,'keys':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']}})
   save(cp/'state.json',{'completed_step':step,'next_fixture':step,'loss':loss.item(),'norm':norm.item()})
   for f in cp.iterdir():
    with f.open('rb') as handle:os.fsync(handle.fileno())
   cp.rename(final_cp);cp=final_cp
   d=os.open(RUN,os.O_RDONLY);os.fsync(d);os.close(d)
   log.write(json.dumps({'stage':'update','step':step,'loss':loss.item(),'gradient_norm':norm.item(),'seconds':time.monotonic()-t,'supervised_tokens':ntok.item(),'peak_mlx_bytes':mx.get_peak_memory()})+'\n');log.flush();os.fsync(log.fileno())
   if step==2:
    saved=dict(tree_flatten(optimizer.state));ad=mx.load(str(cp/'adapters.safetensors'));adam=mx.load(str(cp/'optimizer.safetensors'));rngfile=mx.load(str(cp/'rng.safetensors'));rng=[rngfile[str(i)] for i in range(len(rngfile))]
    model2,tok2=load(str(MODEL),adapter_path=str(cp),lazy=False,trust_remote_code=False,tokenizer_config={'local_files_only':True});model=model2;tok=tok2
    # MLX inference adapter loading does not freeze the base. Re-establish exact LoRA-only boundary.
    freeze_lora_only(model,initial)
    assert all(bool(mx.all(dict(tree_flatten(model.trainable_parameters()))[k]==v).item()) for k,v in ad.items())
    optimizer=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);optimizer.init(model.trainable_parameters());optimizer.state=tree_unflatten(list(adam.items()));mx.random.state=rng;mx.eval(optimizer.state)
    assert all(bool(mx.all(dict(tree_flatten(optimizer.state))[k]==v).item()) for k,v in saved.items());gradfn=nn.value_and_grad(model,default_loss)
    save(RUN/'step2-reload.json',{'adapter_tensors_equal':True,'Adam_state_equal':True,'RNG_restored':True,'next_step':3,'same_process_fresh_model':True})
 final=dict(tree_flatten(model.trainable_parameters()));changed=sum(not bool(mx.all(initial[k]==v).item()) for k,v in final.items())
 probe=model(batches[0][0])[0,-2].astype(mx.float32);mx.eval(probe);delta=float(mx.max(mx.abs(probe-base_probe)).item());assert delta>0 and changed>0
 assert digest(MODEL/'model.safetensors')==before
 save(RUN/'result.json',{'status':'completed','updates':5,'trainable_tensors':84,'parameters':632832,'changed_tensors':changed,'logit_max_delta':delta,'base_file_unchanged':True,'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory(),'next':'Fresh-process adapter test; do not use smoke weights for pilot.'})
if __name__=='__main__':main()

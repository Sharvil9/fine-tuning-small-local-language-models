"""Exactly one owner-authorized extra update, or independent load-only verification."""
import sys,json,os,time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten,tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import default_loss
from smoke_functiongemma_m22 import ROOT,MODEL,TOOLS,freeze_lora_only,finite,save,digest
R=ROOT/'runs/functiongemma-m22/continuation'
CP=ROOT/'runs/functiongemma-m22/smoke/step-02'

def main():
 start=time.monotonic();verify='--verify' in sys.argv
 if not verify:
  assert not (R/'update-started.json').exists(), 'One authorized extra update already attempted; no replay'
  save(R/'recovery-plan.json',{'updates':1,'start':'smoke/step-02','new_fixture':'Remind me to return the library book on Friday','failure':'stop on boundary/nonfinite/base change/pressure; no retry after update started','expected':'atomic checkpoint and fresh-process verify'})
 path=R/'checkpoint' if verify else CP
 mx.set_memory_limit(12*1024**3)
 model,tok=load(str(MODEL),adapter_path=str(path),lazy=False,tokenizer_config={'local_files_only':True},trust_remote_code=False)
 ad=mx.load(str(path/'adapters.safetensors'));trainable=freeze_lora_only(model,ad)
 assert len(trainable)==84 and sum(v.size for v in trainable.values())==632832
 assert all(bool(mx.all(trainable[k]==v).item()) for k,v in ad.items())
 frozen={k:v for k,v in tree_flatten(model.parameters()) if k not in trainable};assert len(frozen)==236
 messages=[{'role':'developer','content':'You are a model that can do function calling with the following functions'},{'role':'user','content':'Remind me to return the library book on Friday'}]
 answer={'role':'assistant','tool_calls':[{'type':'function','function':{'name':'draft_reminder','arguments':{'task':'return the library book','when':'Friday'}}}]}
 prompt=tok.apply_chat_template(messages,tools=TOOLS,tokenize=True,return_dict=False,add_generation_prompt=True)
 full=tok.apply_chat_template(messages+[answer],tools=TOOLS,tokenize=True,return_dict=False);assert full[:len(prompt)]==prompt
 batch=mx.array([full]);lengths=mx.array([[len(prompt),len(full)]])
 if verify:
  info=json.loads((R/'result.json').read_text());assert digest(path/'adapters.safetensors')==info['adapter_sha256']
  logits=model(batch);mx.eval(logits);assert finite({'logits':logits})
  save(R/'fresh-reload.json',{'status':'passed','optimizer_updates':0,'adapter_tensors_equal':True,'trainable_tensors':84,'parameters':632832,'finite_logits':True,'adapter_sha256':info['adapter_sha256'],'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()});return
 opt=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);opt.init(model.trainable_parameters());opt.state=tree_unflatten(list(mx.load(str(CP/'optimizer.safetensors')).items()));mx.eval(opt.state)
 assert int(opt.state['step'].item())==2
 rng=mx.load(str(CP/'rng.safetensors'));mx.random.state=[rng[str(i)] for i in range(len(rng))]
 initial={k:v for k,v in trainable.items()};before=model(batch)[0,-2].astype(mx.float32);mx.eval(before)
 save(R/'update-started.json',{'global_smoke_update':6,'fixture':messages[1]['content'],'Adam_start':2,'trainable_tensors':84,'trainable_parameters':632832})
 (loss,ntok),grad=nn.value_and_grad(model,default_loss)(model,batch,lengths)
 norm=mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for _,v in tree_flatten(grad)));mx.eval(loss,norm,grad)
 assert finite(grad) and bool(mx.isfinite(loss).item()) and int(ntok.item())==len(full)-len(prompt)
 grad=tree_map(lambda g:g*mx.minimum(1.,1./(norm+1e-8)),grad);opt.update(model,grad);mx.eval(model.trainable_parameters(),opt.state)
 final=dict(tree_flatten(model.trainable_parameters()));assert set(final)==set(initial) and finite(final) and finite(opt.state)
 allparams=dict(tree_flatten(model.parameters()));assert all(bool(mx.all(allparams[k]==v).item()) for k,v in frozen.items())
 changed=sum(not bool(mx.all(final[k]==v).item()) for k,v in initial.items());assert changed>0 and int(opt.state['step'].item())==3
 after=model(batch)[0,-2].astype(mx.float32);mx.eval(after);delta=float(mx.max(mx.abs(after-before)).item());assert delta>0
 pending=R/'checkpoint.pending';pending.mkdir();mx.save_safetensors(str(pending/'adapters.safetensors'),final);mx.save_safetensors(str(pending/'optimizer.safetensors'),dict(tree_flatten(opt.state)));mx.save_safetensors(str(pending/'rng.safetensors'),{str(i):v for i,v in enumerate(mx.random.state)})
 save(pending/'adapter_config.json',json.loads((CP/'adapter_config.json').read_text()));save(pending/'state.json',{'global_smoke_update':6,'Adam_step':3,'new_fixture_consumed':True})
 for f in pending.iterdir():
  with f.open('rb') as h:os.fsync(h.fileno())
 pending.rename(R/'checkpoint');fd=os.open(R,os.O_RDONLY);os.fsync(fd);os.close(fd)
 save(R/'result.json',{'status':'extra_update_passed_pending_independent_reload','updates':1,'loss':loss.item(),'gradient_norm':norm.item(),'supervised_tokens':ntok.item(),'trainable_tensors':84,'trainable_parameters':632832,'changed_lora_tensors':changed,'frozen_base_tensors_unchanged':236,'Adam_step':3,'probe_logit_delta':delta,'adapter_sha256':digest(R/'checkpoint/adapters.safetensors'),'seconds':time.monotonic()-start,'peak_mlx_bytes':mx.get_peak_memory()})
if __name__=='__main__':main()

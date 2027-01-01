"""Selected M23 checkpoint load-only recovery check. ZERO optimizer updates."""
import json
import mlx.core as mx
import mlx.optimizers as optim
from mlx.utils import tree_flatten,tree_unflatten
from functiongemma_m23 import R,P,MODEL,read,write,sha,load_model

def main():
 result=read(P/'result.json');step=result['selected_step'];cp=P/'checkpoints'/f'step-{step:05d}'
 assert not (R/'state-verification.json').exists()
 model,tok=load_model(cp);params=dict(tree_flatten(model.trainable_parameters()));assert len(params)==84 and sum(v.size for v in params.values())==632832
 ad=mx.load(str(cp/'adapters.safetensors'));assert set(params)==set(ad) and all(bool(mx.all(params[k]==v).item()) for k,v in ad.items())
 frozen={k:v for k,v in tree_flatten(model.parameters()) if k not in params};assert len(frozen)==236 and sum(v.size for v in frozen.values())==268098176
 saved=mx.load(str(cp/'optimizer.safetensors'));opt=optim.Adam(learning_rate=5e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);opt.init(model.trainable_parameters());opt.state=tree_unflatten(list(saved.items()));mx.eval(opt.state)
 restored=dict(tree_flatten(opt.state));assert set(restored)==set(saved) and all(bool(mx.all(restored[k]==v).item()) for k,v in saved.items());assert int(opt.state['step'].item())==step
 assert all(bool(mx.all(mx.isfinite(v)).item()) for v in restored.values())
 rng=mx.load(str(cp/'rng.safetensors'));mx.random.state=[rng[str(i)] for i in range(len(rng))];assert all(bool(mx.all(v==rng[str(i)]).item()) for i,v in enumerate(mx.random.state))
 state=read(cp/'state.json');assert state['cursor']==step and state['manifest_sha256']==sha(R/'manifest.json') and state['base_checked']
 assert sha(cp/'adapters.safetensors')==result['adapter_sha256'];assert sha(MODEL/'model.safetensors')=='af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b'
 write(R/'state-verification.json',{'status':'verified_load_only','selected_step':step,'optimizer_updates_executed':0,'model_predictions_generated':0,'trainable_tensors':84,'trainable_parameters':632832,'adapter_values_equal':True,'base_tensors':236,'Adam_state_tensors':len(restored),'Adam_state_values_equal':True,'Adam_step':step,'RNG_restored':True,'cursor_and_manifest_match':True,'adapter_sha256':result['adapter_sha256'],'peak_mlx_bytes':mx.get_peak_memory(),'limitation':'No optimizer continuation was executed; actual interrupted-pilot resumption is not established by this load-only check.'})
 print('Selected adapter/Adam/RNG/cursor restored with zero updates.')
if __name__=='__main__':main()

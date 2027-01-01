"""One bounded M24 continuation, reusing the frozen five-tool native contract."""
import argparse
import collections
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
import functiongemma_m23 as prior
from supervise_nlu_release import CalendarDeadline

ROOT = prior.ROOT
R = ROOT / 'runs/functiongemma-m24'
D = R / 'data'
P = R / 'pilot'
START = prior.P / 'checkpoints/step-03000'
START_SHA = 'ad98fdc76c629137a03eb3f274069dc34b3739dab7e90a0de7554814c98d1e86'
MODEL, GEN, LORA, TOOLS, POS = prior.MODEL, prior.GEN, prior.LORA, prior.TOOLS, prior.POS
read, write, event, sha = prior.read, prior.write, prior.event, prior.sha
native, validate, exact, encode = prior.native, prior.validate, prior.exact, prior.encode


def metrics(rows, predictions):
    result = prior.metrics(rows, predictions)
    result['clarification_by_subtype'] = {}
    for subtype in sorted({x.get('clarification_subtype') for x in rows if x.get('clarification_subtype')}):
        pairs = [(x, p) for x, p in zip(rows, predictions) if x.get('clarification_subtype') == subtype]
        result['clarification_by_subtype'][subtype] = prior.metrics([x for x,p in pairs], [p for x,p in pairs])
    accepted = result['accepted_supported_call']
    incorrect = accepted - result['correct_accepted_supported_call']
    result['incorrect_accepted_supported_calls'] = incorrect
    result['incorrect_accepted_call_rate_conditional'] = incorrect / accepted if accepted else None
    result['incorrect_accepted_call_rate_all_inputs'] = incorrect / len(rows)
    return result


def eligible(score, start):
    return (score['clarification_success_rate'] >= .70 and
            score['unsupported_false_activation'] <= .05 and
            score['supported_over_rejection'] <= .05 and
            score['supported_accuracy'] >= start['supported_accuracy'] - .0300000001)


def select_checkpoint(scores, start):
    trained = [s for s in scores if s['step'] > 0]
    assert trained
    admissible = [s for s in trained if eligible(s, start)]
    if admissible:
        chosen = max(admissible, key=lambda s: (s['supported_accuracy'], s['argument_f1'], s['clarification_success_rate'], -s['step']))
        return chosen, 'selection_eligible_development_candidate'
    chosen = max(trained, key=lambda s: ((s['supported_accuracy'] + s['clarification_success_rate'] +
                      s['unsupported_success_rate']) / 3, s['supported_accuracy'], s['argument_f1'], -s['step']))
    return chosen, 'diagnostic_fallback_not_eligible'


def original_base_names(frozen_names, lora_names):
    """Unwrap only the known adapted Linear modules; do not rewrite other keys."""
    prefixes={name.rsplit('.',1)[0] for name in lora_names}
    aliases={prefix+'.linear.weight':prefix+'.weight' for prefix in prefixes}
    mapping={name:aliases.get(name,name) for name in frozen_names}
    assert len(set(mapping.values()))==len(mapping),'base key alias collision'
    return mapping


def freeze():
    from transformers import AutoTokenizer
    assert sha(START/'adapters.safetensors') == START_SHA
    tok = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    lengths, hashes = {}, {}
    for split in ['train','selection','comparison']:
        rows = read(D/f'{split}.json'); lengths[split] = []
        for row in rows:
            prompt, full = encode(tok, row)
            assert len(full) - len(prompt) <= GEN['max_tokens'], 'supervised completion exceeds generation budget'
            row['prompt_ids'], row['full_ids'] = prompt, full
            row['prompt_sha256'] = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            lengths[split].append(len(full))
        path = D/f'{split}-tokens.json';write(path,rows);hashes[split]=sha(path)
    n=len(read(D/'train.json'));assert n<=2400
    schedule=list(range(350,n+1,350))
    if schedule[-1]!=n:schedule.append(n)
    sources=['functiongemma_m24.py','prepare_functiongemma_m24.py','score_functiongemma_m24.py',
             'functiongemma_m23.py','functiongemma_m22.py','smoke_functiongemma_m22.py',
             'score_functiongemma_m23_independent.py','supervise_nlu_release.py']
    manifest={'model_revision':MODEL.name,'model_sha256':'af4f8a7c4c5eb82291759fd828720c7bcfcb92a5274556d13dde3caccf5f427b',
        'starting_adapter_sha256':START_SHA,'tools':TOOLS,'developer':prior.DEVELOPER,'generation':GEN,
        'tokenized_sha256':hashes,'sequence_cap':max(max(v) for v in lengths.values()),
        'lengths':{s:{'min':min(v),'max':max(v)} for s,v in lengths.items()},
        'preparation':read(D/'preparation.json'),'curated_spec_sha256':sha(R/'curated-spec.json'),
        'training':{'rank':8,'direct_scale':8,'dropout':0,'layers':6,'target_projections':LORA['lora_parameters']['keys'],
            'Adam_lr':2e-5,'betas':[.9,.999],'eps':1e-8,'bias_correction':True,'fresh_Adam':True,
            'initialization':'M23 step3000 adapter; continued adaptation, not M23 optimizer resumption',
            'batch_size':1,'gradient_clip':1.,'seed':42,'updates':n,'max_updates':2400,'calendar_seconds':7200,
            'activation_checkpointing':False,'completion_only':True,'truncation':False,
            'selection_checkpoints':schedule,'recovery_every_update':True,'rolling_generations_retained':2},
        'selection':{'step0':'reference only','eligibility':{'clarification_min':.70,'raw_unsupported_FA_max':.05,
            'supported_over_rejection_max':.05,'supported_decline_from_start_max':.03},
            'rank':'supported exact, argument F1, clarification exact, earliest step',
            'fallback':'Trained candidates only: maximize mean(supported exact, clarification exact, unsupported exact); ties supported exact, argument F1, earliest. Diagnostic only, never eligible.'},
        'comparison':{'principal':'CminusB strict supported exact on300; paired whole connected families10000draws seed42',
            'normalization':'none; unchanged m23-native-v1 strict source spans',
            'promotion':'All five practical targets, positive supported gain with paired95lower>0 and positive natural-supported point gain; selection-eligible required',
            'practical_targets':{'supported_min':.80,'clarification_min':.85,'unsupported_FA_max':.05,'over_rejection_max':.05,'syntax_min':.98}},
        'source_sha256':{name:sha(ROOT/'scripts'/name) for name in sources},
        'recovery':'Never reset registered calendar deadline. Resume only verified exact atomic cursor without attempted unsaved tail; otherwise stop incomplete. No extra epoch/run.'}
    assert sha(MODEL/'model.safetensors')==manifest['model_sha256']
    write(R/'manifest.json',manifest)
    print(json.dumps({'sequence_cap':manifest['sequence_cap'],'lengths':manifest['lengths'],'updates':n,'schedule':schedule}))


def check():
    m=read(R/'manifest.json');assert m['tools']==TOOLS and m['developer']==prior.DEVELOPER and m['generation']==GEN
    assert sha(START/'adapters.safetensors')==START_SHA
    for split,h in m['tokenized_sha256'].items():assert sha(D/f'{split}-tokens.json')==h
    for name,h in m['source_sha256'].items():assert sha(ROOT/'scripts'/name)==h,name
    return m


def adapter_for(condition):
    if condition=='A':return None
    if condition=='B':return START
    return P/'checkpoints'/f"step-{read(P/'result.json')['selected_step']:05d}"


def predict(model,tok,row,condition,adapter):
    result=prior.predict(model,tok,row,condition,adapter)
    if 'prompt_ids' in row:assert result['prompt_ids']==row['prompt_ids'] and result['prompt_sha256']==row['prompt_sha256']
    return result


def benchmark(condition,split='comparison'):
    check();rows=read(D/f'{split}-tokens.json');adapter=adapter_for(condition)
    out=R/f'predictions/{condition}/{split}';out.mkdir(parents=True,exist_ok=True)
    assert not (out/'summary.json').exists(),'completed condition must not be repeated'
    model,tok=prior.load_model(adapter)
    if adapter:
        import mlx.core as mx
        from mlx.utils import tree_flatten
        params=dict(tree_flatten(model.trainable_parameters()));saved=mx.load(str(adapter/'adapters.safetensors'))
        assert set(params)==set(saved) and len(params)==84 and sum(v.size for v in params.values())==632832
        assert all(bool(mx.all(params[k]==v).item()) for k,v in saved.items())
    ps=[]
    for i,row in enumerate(rows):
        path=out/f'{i:04d}.json'
        if path.exists():p=read(path)
        else:p=predict(model,tok,row,condition,adapter);write(path,p)
        assert p['source_id']==row['source_id'] and p['prompt_ids']==row['prompt_ids'] and p['generation']==GEN
        ps.append(p)
        if (i+1)%50==0:print(f'{condition}/{split}:{i+1}/{len(rows)}',flush=True)
    write(out/'summary.json',metrics(rows,ps));print('benchmark complete',condition,split,flush=True)


def checkpoint(model,opt,step,initial,frozen,clock,archive):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    params=dict(tree_flatten(model.trainable_parameters()));assert set(params)==set(initial) and len(params)==84
    if archive:
        allp=dict(tree_flatten(model.parameters()));assert all(bool(mx.all(allp[k]==v).item()) for k,v in frozen.items())
    base=P/'recovery';base.mkdir(exist_ok=True);pending=base/f'.pending-{step:05d}';pending.mkdir()
    mx.save_safetensors(str(pending/'adapters.safetensors'),params)
    mx.save_safetensors(str(pending/'optimizer.safetensors'),dict(tree_flatten(opt.state)))
    mx.save_safetensors(str(pending/'rng.safetensors'),{str(i):v for i,v in enumerate(mx.random.state)})
    write(pending/'adapter_config.json',LORA)
    write(pending/'state.json',{'completed_updates':step,'cursor':step,'manifest_sha256':sha(R/'manifest.json'),
        'starting_adapter_sha256':START_SHA,'Adam_step':int(opt.state['step'].item()),
        'changed_tensors_from_M23':sum(not bool(mx.all(params[k]==v).item()) for k,v in initial.items()),
        'base_checked':archive,'deadline_unix':clock.deadline_unix,**clock.sample(),
        'artifact_sha256':{n:sha(pending/n) for n in ['adapters.safetensors','optimizer.safetensors','rng.safetensors']}})
    for f in pending.iterdir():
        with f.open('rb') as stream:os.fsync(stream.fileno())
    final=base/f'step-{step:05d}';pending.rename(final)
    fd=os.open(base,os.O_RDONLY);os.fsync(fd);os.close(fd)
    if archive:
        dst=P/'checkpoints'/f'step-{step:05d}';tmp=dst.with_name('.pending-'+dst.name);shutil.copytree(final,tmp)
        for f in tmp.iterdir():
            with f.open('rb') as stream:os.fsync(stream.fileno())
        tmp.rename(dst)
        fd=os.open(dst.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)
    for obsolete in sorted(base.glob('step-*'))[:-2]:shutil.rmtree(obsolete)


def train(resume=False,continue_initialization=False):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten,tree_unflatten,tree_map
    from mlx_lm.tuner.trainer import default_loss
    from smoke_functiongemma_m22 import finite,freeze_lora_only
    assert not (resume and continue_initialization)
    m=check();deadline=read(R/'training-deadline.json');clock=CalendarDeadline(7200,deadline['deadline_unix']);clock.assert_open()
    rows=read(D/'train-tokens.json');selection=read(D/'selection-tokens.json');start_score=read(R/'predictions/B/selection/summary.json')
    start=time.monotonic();calendar_start=time.time();cursor=0
    if resume:
        cp=sorted((P/'recovery').glob('step-*'))[-1];state=read(cp/'state.json');cursor=state['cursor']
        assert state['manifest_sha256']==sha(R/'manifest.json') and state['deadline_unix']==deadline['deadline_unix']
        assert time.time()>=state['calendar_unix']-5,'calendar clock regressed while interrupted'
        for name,h in state['artifact_sha256'].items():assert sha(cp/name)==h
        reconcile=prior.verify_recovery_ledger([json.loads(x) for x in (P/'events.jsonl').read_text().splitlines()],cursor,rows)
        model,tok=prior.load_model(cp)
        if reconcile:event(P/'events.jsonl',{'stage':'update','step':cursor,'source_id':rows[cursor-1]['source_id'],'reconciled_from_atomic_state':True})
    else:
        if continue_initialization:
            assert read(R/'initialization-failure.json')['optimizer_updates']==0
            assert not any(p.is_file() for p in P.rglob('*')),'not an empty zero-update initialization'
            assert (P/'checkpoints').is_dir()
        else:
            P.mkdir(exist_ok=False);(P/'checkpoints').mkdir()
        model,tok=prior.load_model(START)
    names=dict(tree_flatten(model.trainable_parameters()));freeze_lora_only(model,names)
    params=dict(tree_flatten(model.trainable_parameters()));initial=mx.load(str(START/'adapters.safetensors'))
    assert set(params)==set(initial) and len(params)==84 and sum(v.size for v in params.values())==632832
    if not resume:assert all(bool(mx.all(params[k]==v).item()) for k,v in initial.items())
    frozen={k:v for k,v in tree_flatten(model.parameters()) if k not in initial};assert len(frozen)==236
    base=mx.load(str(MODEL/'model.safetensors'));aliases=original_base_names(frozen,initial)
    assert set(base)==set(aliases.values()) and sum(v.size for v in frozen.values())==268098176
    assert all(bool(mx.all(v==base[aliases[k]]).item()) for k,v in frozen.items());del base
    opt=optim.Adam(learning_rate=2e-5,betas=[.9,.999],eps=1e-8,bias_correction=True);opt.init(model.trainable_parameters())
    if resume:
        saved=mx.load(str(cp/'optimizer.safetensors'));opt.state=tree_unflatten(list(saved.items()));mx.eval(opt.state)
        assert int(opt.state['step'].item())==cursor and all(bool(mx.all(dict(tree_flatten(opt.state))[k]==v).item()) for k,v in saved.items())
        rng=mx.load(str(cp/'rng.safetensors'));mx.random.state=[rng[str(i)] for i in range(len(rng))]
    else:
        assert int(opt.state['step'].item())==0
        write(P/'initial.json',{'adapter_values_match_M23':True,'starting_adapter_sha256':START_SHA,
            'fresh_Adam':True,'Adam_step':0,'trainable_tensors':84,'trainable_parameters':632832,'base_tensors_equal_original':236,
            'known_LoRA_base_weight_aliases':sum(k!=v for k,v in aliases.items()),'continued_zero_update_initialization':continue_initialization})
        checkpoint(model,opt,0,initial,frozen,clock,True)
    records=[read(p) for p in sorted((P/'checkpoints').glob('*/selection.json'))]
    def evaluate(step,generate=True):
        cp=P/'checkpoints'/f'step-{step:05d}';ps=[];weighted=total=0
        for i,row in enumerate(selection):
            clock.assert_open()
            loss,ntok=default_loss(model,mx.array([row['full_ids']]),mx.array([[len(row['prompt_ids']),len(row['full_ids'])]]));mx.eval(loss,ntok)
            assert bool(mx.isfinite(loss).item());weighted+=float(loss.item())*int(ntok.item());total+=int(ntok.item())
            if generate:
                p=predict(model,tok,row,f'checkpoint-{step}',cp);write(cp/'selection'/f'{i:04d}.json',p)
            else:p=read(R/f'predictions/B/selection/{i:04d}.json')
            ps.append(p)
        s=metrics(selection,ps);s.update(step=step,validation_loss=weighted/total,eligible=eligible(s,start_score))
        write(cp/'selection.json',s);records.append(s)
        print(json.dumps({k:s[k] for k in ['step','supported_accuracy','clarification_success_rate','unsupported_false_activation','supported_over_rejection','eligible','validation_loss']}),flush=True)
    if not resume:evaluate(0,False)
    gradfn=nn.value_and_grad(model,default_loss)
    for step in range(cursor+1,len(rows)+1):
        timing=clock.assert_open();row=rows[step-1];assert step<=2400 and len(row['full_ids'])<=m['sequence_cap']
        assert set(dict(tree_flatten(model.trainable_parameters())))==set(initial)
        event(P/'events.jsonl',{'stage':'update_started','step':step,'source_id':row['source_id'],'calendar_unix':timing['calendar_unix']});t=time.monotonic()
        (loss,ntok),grad=gradfn(model,mx.array([row['full_ids']]),mx.array([[len(row['prompt_ids']),len(row['full_ids'])]]))
        norm=mx.sqrt(sum(mx.sum(v.astype(mx.float32)**2) for _,v in tree_flatten(grad)));mx.eval(loss,norm,grad)
        assert finite(grad) and bool(mx.isfinite(loss).item()) and bool(mx.isfinite(norm).item()) and int(ntok.item())==len(row['full_ids'])-len(row['prompt_ids'])
        clock.assert_open()  # An expired calendar deadline never authorizes an optimizer update.
        opt.update(model,tree_map(lambda g:g*mx.minimum(1.,1./(norm+1e-8)),grad));mx.eval(model.trainable_parameters(),opt.state)
        assert finite(model.trainable_parameters()) and finite(opt.state) and int(opt.state['step'].item())==step
        archival=step in m['training']['selection_checkpoints'];checkpoint(model,opt,step,initial,frozen,clock,archival)
        event(P/'events.jsonl',{'stage':'update','step':step,'source_id':row['source_id'],'loss':float(loss.item()),'gradient_norm':float(norm.item()),
            'supervised_tokens':int(ntok.item()),'seconds':time.monotonic()-t,'peak_mlx_bytes':mx.get_peak_memory(),**clock.sample()});mx.clear_cache()
        if archival:evaluate(step);mx.clear_cache()
    chosen,status=select_checkpoint(records,start_score);cp=P/'checkpoints'/f"step-{chosen['step']:05d}"
    clock.assert_open()
    assert sha(MODEL/'model.safetensors')==m['model_sha256'] and sha(START/'adapters.safetensors')==START_SHA
    write(P/'result.json',{'status':'completed_one_pass','updates':len(rows),'unique_source_ids':len({x['source_id'] for x in rows}),
        'selected_step':chosen['step'],'selection_status':status,'adapter_sha256':sha(cp/'adapters.safetensors'),'final_step':len(rows),
        'elapsed_seconds':time.monotonic()-start,'calendar_elapsed_seconds':time.time()-calendar_start,'peak_mlx_bytes':mx.get_peak_memory(),
        'selection':records,'starting_adapter_sha256':START_SHA,'fresh_Adam':True,'deadline_unix':deadline['deadline_unix']})
    print('TRAIN COMPLETED',flush=True)


def demo(condition,text):
    check();adapter=adapter_for(condition);model,tok=prior.load_model(adapter);p=predict(model,tok,{'source_id':'live-owner-request','text':text},condition,adapter)
    call,error=native(p['raw'],p['finish']);p.pop('prompt_ids')
    print(json.dumps({**p,'parsed':call,'parse_error':error,'structural_errors':validate(call,text),
        'semantic_correctness':'Unscored without independent reference','effects':'none'}))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['freeze','benchmark','train','demo'])
    parser.add_argument('--condition',choices=['A','B','C'],default='A');parser.add_argument('--split',default='comparison');parser.add_argument('--text');parser.add_argument('--resume',action='store_true');parser.add_argument('--continue-initialization',action='store_true');a=parser.parse_args()
    if a.phase=='freeze':freeze()
    elif a.phase=='benchmark':benchmark(a.condition,a.split)
    elif a.phase=='train':train(a.resume,a.continue_initialization)
    else:demo(a.condition,a.text)


if __name__=='__main__':main()

"""CPU-only tests. Fixture runners never stand in for the live-model evidence."""
import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from project01 import functiongemma_lab as lab
from project01.functiongemma_reviews import ReviewStore
from project01.functiongemma_runtime import inspect_prediction, strict_match

TEXT='Remind me to file the form tomorrow.'
REF={'operation':'draft_reminder','arguments':{'task':'file the form','when':'tomorrow'}}


def prediction(call=REF, finish='stop'):
    raw='<start_function_call>call:'+call['operation']+'{'+','.join(k+':<escape>'+v+'<escape>' for k,v in call['arguments'].items())+'}<end_function_call>'
    return {'raw':raw,'finish':finish,'prompt_sha256':'fixture','model_revision':'fixture','generation':{},'parsed':call,'structurally_valid':True}


def reference(store,r,primary=REF,**kwargs):
    return store.reference(r['id'],dict(primary=primary,status='resolved',confidence='high',**kwargs))


def save_prediction(store,r,call=REF,model='m23'):
    run=str(time.monotonic());store.start_run(r['id'],run,[model]);r=store.add_prediction(r['id'],run,model,prediction(call));store.finish_run(r['id'],run,'complete');return r['predictions'][-1]


def wait(manager,jid):
    deadline=time.monotonic()+3
    while time.monotonic()<deadline:
        job=manager.get(jid)
        if job['status']!='running':return job
        time.sleep(.01)
    pytest.fail('fixture job stalled')


@pytest.fixture
def store(tmp_path):return ReviewStore(tmp_path/'private')


def test_blind_guard_and_reference_sealed_across_later_edits(store):
    r=store.create(TEXT,'blind')
    with pytest.raises(ValueError,match='before revealing'):store.start_run(r['id'],'one',['m23'])
    r=reference(store,r);p=save_prediction(store,r)
    r=reference(store,r,{'operation':'draft_reminder','arguments':{'task':'file the form'}})
    assert r['references'][0]['basis']=='before_predictions'
    assert r['references'][1]['basis']=='post_prediction'
    assert p['reference_revision']==1
    assert store.summary()['models']['m23']['strict_correct']==1
    assert store.summary()['groups']['prospective']==1


def test_equivalent_judgment_separate_from_strict_and_alternatives(store):
    r=reference(store,store.create(TEXT,'blind'),alternatives=[{'operation':'draft_reminder','arguments':{'task':'the form','when':'tomorrow'}}])
    p=save_prediction(store,r,{'operation':'draft_reminder','arguments':{'task':'the form','when':'tomorrow'}})
    m=store.summary()['models']['m23'];assert m['strict_correct']==m['semantic_n']==0
    store.judgment(r['id'],dict(prediction_id=p['id'],reference_revision=1,category='equivalent'))
    m=store.summary()['models']['m23'];assert (m['strict_correct'],m['semantic_correct'],m['semantic_n'])==(0,1,1)


@pytest.mark.parametrize('status,confidence',[('unresolved','high'),('resolved','disputed')])
def test_unresolved_reference_excluded_and_retained(store,status,confidence):
    r=store.create(TEXT,'blind');r=store.reference(r['id'],dict(primary=None if status=='unresolved' else REF,status=status,confidence=confidence))
    save_prediction(store,r);m=store.summary()['models']['m23'];assert m['strict_n']==0 and m['unresolved']==1
    assert store.summary()['totals']['unresolved_references']==1


def test_exploratory_annotation_never_prospective(store):
    r=store.create(TEXT,'exploratory');save_prediction(store,r);reference(store,r)
    assert store.summary()['models']['m23']['strict_n']==0
    assert store.summary(bucket='exploratory')['models']['m23']['strict_n']==1


def test_local_prior_exposure_cannot_become_blind_evidence(store):
    store.mark_exposed(TEXT);r=reference(store,store.create(TEXT,'blind'));save_prediction(store,r)
    assert r['references'][0]['basis']=='post_prediction'
    assert store.summary()['models']['m23']['strict_n']==0


def test_agent_annotations_not_owner_metrics_and_restart(tmp_path):
    s=ReviewStore(tmp_path,'agent_verification');r=reference(s,s.create(TEXT,'blind'));save_prediction(s,r)
    s=ReviewStore(tmp_path,'agent_verification')
    assert s.summary()['totals']['records']==0
    assert s.summary('agent_verification')['models']['m23']['strict_correct']==1


def test_corrections_preserve_original_and_allow_new_user_information(store):
    r=reference(store,store.create(TEXT,'blind'));p=save_prediction(store,r)
    edited={'operation':'draft_reminder','arguments':{'task':'mail the parcel'}}
    r=store.correction(r['id'],dict(prediction_id=p['id'],interpretation=edited))
    assert r['predictions'][0]==p and r['references'][0]['primary']==REF
    assert r['corrections'][0]['supplies_new_information']


def test_export_import_integrity_conflict_and_unverified(store,tmp_path):
    r=reference(store,store.create(TEXT,'blind'));save_prediction(store,r);export=store.export();content=(store.directory/'exports'/export['filename']).read_text()
    target=ReviewStore(tmp_path/'imported');assert target.import_text(content)['added']==1
    assert target.import_text(content)['already_present']==1
    assert target.summary()['models']['m23']['strict_n']==0
    assert target.summary(bucket='imported')['models']['m23']['strict_n']==1
    assert target.get(r['id'])['imported_unverified']
    lines=content.splitlines();body=json.loads(lines[1]);body['record']['text']='changed';bad=lines[0]+'\n'+json.dumps(body)
    with pytest.raises(ValueError):target.import_text(bad)
    assert target.get(r['id'])['text']==TEXT
    for content2 in ['[]',content.replace('"records": 1','"records": 2')]:
        with pytest.raises(ValueError):target.import_text(content2)


def test_failed_attempt_is_retained_in_denominator_no_retry_cherry_pick(store):
    r=reference(store,store.create(TEXT,'blind'));store.start_run(r['id'],'failed',['m23']);store.add_prediction(r['id'],'failed','m23',error='timeout');store.finish_run(r['id'],'failed','error');save_prediction(store,r)
    m=store.summary()['models']['m23'];assert (m['strict_n'],m['strict_correct'],m['failed_attempts'])==(1,0,1)


def test_interrupted_attempt_recovery_never_runs_model(store):
    r=reference(store,store.create(TEXT,'blind'));store.start_run(r['id'],'running',['m23']);store.recover_interrupted()
    assert store.get(r['id'])['runs'][0]['status']=='interrupted'


@pytest.mark.parametrize('suffix,finish',[('commentary','stop'),('','length')])
def test_native_invalid_output_not_repaired(suffix,finish):
    p=prediction(finish=finish);p['raw']+=suffix
    assert inspect_prediction(p,TEXT)[1] and not strict_match(TEXT,REF,p)


def test_sequential_jobs_cross_instance_lock_and_prompt_mismatch(store,tmp_path,monkeypatch):
    monkeypatch.setattr(lab,'APP_ROOT',tmp_path/'locks');entered=threading.Event();release=threading.Event();calls=[]
    def runner(model,text,phase):
        calls.append(model);phase('generating');entered.set();assert release.wait(2);return prediction()
    m=lab.Comparisons(store,runner);other=lab.Comparisons(store,runner);jid=m.submit(dict(text=TEXT,models=['base','m23','m24']));assert entered.wait(1)
    with pytest.raises(BlockingIOError):other.submit(dict(text=TEXT,models=['base']))
    release.set();assert wait(m,jid)['status']=='complete' and calls==['base','m23','m24']
    r=m.adopt(jid);assert r['annotation_mode']=='exploratory' and len(r['predictions'])==3
    assert m.adopt(jid)['id']==r['id']
    def mismatched(model,*args):
        p=prediction();p['prompt_sha256']=model;return p
    m=lab.Comparisons(store,mismatched);job=wait(m,m.submit(dict(text=TEXT,models=['base','m23','m24'])))
    assert job['conditions'][1]['phase']=='error' and job['conditions'][2]['phase']=='blocked'


def test_api_local_only_blind_guard_assets_and_private_logs(store,tmp_path,monkeypatch,capsys):
    monkeypatch.setattr(lab,'APP_ROOT',tmp_path/'locks');server=lab.Server(('127.0.0.1',0),store,lambda *args:pytest.fail('no model expected'));thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
    def req(path,body=None,headers=None):
        return urlopen(Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json',**(headers or {})}),timeout=2)
    try:
        assert req('/').status==req('/lab.js').status==200
        assert json.load(req('/health'))['training'] is False
        r=json.load(req('/api/reviews',dict(text=TEXT,mode='blind')))
        with pytest.raises(HTTPError) as e:req('/api/compare',dict(text=TEXT,models=['m23'],review_id=r['id']))
        assert e.value.code==400
        with pytest.raises(HTTPError):req('/health',headers={'Host':'evil.example'})
        with pytest.raises(HTTPError):req('/api/reviews',dict(text=TEXT,mode='blind'),{'Origin':'http://evil.example'})
        assert TEXT not in capsys.readouterr().err
    finally:server.shutdown();server.server_close();thread.join()


def test_resource_failure_preserves_blind_reference_and_blocks_later_workers(store,tmp_path,monkeypatch):
    monkeypatch.setattr(lab,'APP_ROOT',tmp_path/'locks');r=reference(store,store.create(TEXT,'blind'));calls=[]
    def stopped(model,*_):
        calls.append(model);raise lab.ResourceStop('fixture deadline reached')
    manager=lab.Comparisons(store,stopped);job=wait(manager,manager.submit(dict(text=TEXT,models=['base','m23'],review_id=r['id'])))
    saved=store.get(r['id']);assert calls==['base'] and saved['references'][0]['primary']==REF
    assert saved['predictions'][0]['error']=='fixture deadline reached' and job['conditions'][1]['phase']=='blocked'
    assert not manager.busy.locked()


def test_malformed_import_and_review_ids_fail_without_writes(store):
    for value in [None,{},'../private']:
        with pytest.raises(ValueError):store.get(value)
    for content in ['null','{"schema":"project01.functiongemma.review.v1","kind":"header","records":1}\n[]','{"kind":"header","kind":"header"}']:
        with pytest.raises(ValueError):store.import_text(content)
    assert store.all()==[]

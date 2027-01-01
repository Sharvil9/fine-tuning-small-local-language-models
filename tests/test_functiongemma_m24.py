"""Focused M24 partition, selection and order checks; no model inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import functiongemma_m24 as m
from prepare_functiongemma_m24 import family_components,interleave,masked_text


def test_same_masked_wording_across_operations_is_one_family():
    rows=[{'text':'Please save a reminder to check valves on Friday','operation':op,
        'arguments':{'task':'check valves','when':'on Friday'}} for op in ['draft_reminder','preview_removal']]
    assert family_components(rows)[0]==family_components(rows)[1]


def test_contrast_parent_links_complete_and_missing_task_across_labels():
    a={'text':'Record a reminder to inspect gears','arguments':{'task':'inspect gears'},'contrast_family':'one'}
    b={'text':'Record a reminder','arguments':{'field':'task'},'contrast_family':'one'}
    c={'text':'Record a reminder','arguments':{},'operation':'find_reminders'}
    assert len(set(family_components([a,b,c])))==1


def test_task_and_time_labels_do_not_split_mask_identity():
    a={'text':'Please remind me on Friday','arguments':{'task':'on Friday'}}
    b={'text':'Please remind me on Friday','arguments':{'when':'on Friday'}}
    assert masked_text(a)==masked_text(b)


def test_interleaving_is_deterministic_unique_and_distributed():
    rows=[{'source_id':str(i),'operation':'request_clarification' if i<60 else 'draft_reminder',
           'clarification_subtype':'creation_missing_task' if i<60 else None} for i in range(200)]
    a=interleave(rows);assert a==interleave(rows) and len({x['source_id'] for x in a})==200
    assert all(sum(x['operation']=='request_clarification' for x in a[i:i+40])>=10 for i in range(0,200,40))


def score(step,supported=.7,clarify=.8,fa=0,over=0,f1=.8):
    return {'step':step,'supported_accuracy':supported,'clarification_success_rate':clarify,
        'unsupported_false_activation':fa,'supported_over_rejection':over,'argument_f1':f1,'unsupported_success_rate':1-fa}


def test_zero_clarification_cannot_win_hard_eligibility():
    start=score(0,supported=.7,clarify=0)
    chosen,status=m.select_checkpoint([score(350,supported=.9,clarify=0),score(700,supported=.72)],start)
    assert chosen['step']==700 and status=='selection_eligible_development_candidate'


def test_supported_regression_and_overrejection_disqualify():
    start=score(0)
    assert not m.eligible(score(350,supported=.66),start)
    assert not m.eligible(score(350,over=.06),start)
    assert not m.eligible(score(350,fa=.06),start)
    assert m.eligible(score(350,supported=.67),start)


def test_fallback_is_declared_diagnostic_and_never_starting_adapter():
    start=score(0,clarify=0)
    chosen,status=m.select_checkpoint([start,score(350,clarify=.5),score(700,clarify=.6)],start)
    assert chosen['step']==700 and status=='diagnostic_fallback_not_eligible'


def test_ties_choose_earliest_and_invalid_calls_do_not_count_as_clarification():
    chosen,_=m.select_checkpoint([score(700),score(350)],score(0))
    assert chosen['step']==350
    row={'source_id':'x','text':'Write a reminder','operation':'request_clarification','arguments':{'field':'task'},'source_kind':'test','clarification_subtype':'creation_missing_task'}
    p={'source_id':'x','raw':'Please tell me the task','finish':'stop'}
    result=m.metrics([row],[p]);assert result['clarification_success_rate']==0 and result['structural_acceptance']==0


def test_demo_examples_are_available_without_model_loading():
    import json,subprocess
    script=Path(__file__).resolve().parents[1]/'scripts/compare_functiongemma_m24.py'
    result=subprocess.run([sys.executable,str(script),'--list-examples'],check=True,capture_output=True,text=True)
    cases=json.loads(result.stdout)
    assert len(cases)==7 and cases[1]['reference']['operation']=='request_clarification'


def test_frozen_base_comparison_unwraps_only_known_lora_linear_modules():
    prefix='model.layers.17.self_attn.q_proj'
    mapping=m.original_base_names([prefix+'.linear.weight','other.linear.weight'],[prefix+'.lora_a',prefix+'.lora_b'])
    assert mapping=={prefix+'.linear.weight':prefix+'.weight','other.linear.weight':'other.linear.weight'}

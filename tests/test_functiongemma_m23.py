"""Focused M23 contract/scoring/recovery regressions; no model or optimizer updates."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import functiongemma_m23 as m

def call(op,args=''):
 return '<start_function_call>call:'+op+'{'+args+'}<end_function_call>'
def row(op,args):return {'source_id':'case','text':'Remind me to call Mira on Tuesday','operation':op,'arguments':args,'source_kind':'test'}
def pred(raw):return {'source_id':'case','raw':raw,'finish':'stop'}

def test_negative_outcomes_require_valid_explicit_native_calls():
 r=row('unsupported_request',{})
 assert m.exact(r,pred(call('unsupported_request')))==1
 assert m.exact(r,pred('I cannot do that'))==0
 assert m.exact(r,pred(call('unknown_function')))==0
 assert m.exact(r,pred(call('unsupported_request','task:<escape>anything<escape>')))==0

def test_missing_task_clarification_and_terse_search_are_distinct():
 assert not m.validate(m.native(call('request_clarification','field:<escape>task<escape>'))[0],r'anything')
 assert m.validate(m.native(call('request_clarification'))[0],'anything')
 assert not m.validate(m.native(call('find_reminders'))[0],'Reminders?')
 assert m.validate(m.native(call('draft_reminder'))[0],'Remind me')

def test_structural_acceptance_is_not_exactness():
 r=row('draft_reminder',{'task':'call Mira','when':'on Tuesday'})
 p=pred(call('draft_reminder','task:<escape>call Mira<escape>,when:<escape>Tuesday<escape>'))
 assert not m.validate(m.native(p['raw'])[0],r['text'])
 assert not m.exact(r,p)

def test_multiple_calls_are_raw_activation_but_not_successful_rejection():
 r=row('unsupported_request',{});raw=call('find_reminders')+call('unsupported_request')
 assert m.native(raw)[0] is None
 s=m.metrics([r],[pred(raw)])
 assert s['unsupported_false_activation']==1 and s['unsupported_success_rate']==0
 assert s['validator_accepted_false_activation']==0

@pytest.mark.parametrize('raw',[call('find_reminders')+',','note '+call('find_reminders'),call('find_reminders','when:<escape>Tuesday<escape>,'),call('find_reminders','when:<escape>x<escape>,when:<escape>x<escape>')])
def test_ambiguous_or_commentary_native_rejected(raw):assert m.native(raw)[0] is None

def test_native_values_can_contain_commas_and_braces():
 parsed,error=m.native(call('draft_reminder','task:<escape>read {notes}, carefully<escape>'))
 assert parsed['arguments']['task']=='read {notes}, carefully' and error is None

def test_restoration_disallows_replay_and_out_of_order_sources():
 rows=[{'source_id':'a'},{'source_id':'b'}]
 good=[{'stage':'update_started','step':1},{'stage':'update','step':1,'source_id':'a'}]
 assert m.verify_recovery_ledger(good,1,rows) is False
 assert m.verify_recovery_ledger(good+[{'stage':'update_started','step':2}],2,rows) is True
 with pytest.raises(AssertionError):m.verify_recovery_ledger(good+[{'stage':'update_started','step':2}],1,rows)
 with pytest.raises(AssertionError):m.verify_recovery_ledger([{'stage':'update','step':1,'source_id':'b'}],1,rows)


def test_conversion_alignment_is_complete():
 from prepare_functiongemma_m23 import abstract
 source={'utterance':'remind me at 7:30','semantic_parse':'[IN:CREATE_REMINDER remind [SL:PERSON_REMINDED me ] [SL:DATE_TIME at 7 : 30 ] ]'}
 assert abstract(source)[1]['DATE_TIME']==['at 7:30']
 source['utterance']='remind me at 7:30 extra'
 with pytest.raises(ValueError):abstract(source)

def test_conversion_does_not_label_obvious_task_inside_date_as_missing():
 from prepare_functiongemma_m23 import abstract,safe_clarify
 row={'utterance':'Remind me before my call with career services','semantic_parse':'[IN:CREATE_REMINDER Remind [SL:PERSON_REMINDED me ] [SL:DATE_TIME before my call with career services ] ]'}
 tree,values,ranges,_=abstract(row)
 assert not safe_clarify(row,tree,values,ranges)


def test_natural_and_constructed_family_identity_uses_the_same_mask():
 from prepare_functiongemma_m23 import abstract,binding_family
 source={'utterance':'Remind me on Friday','semantic_parse':'[IN:CREATE_REMINDER Remind [SL:PERSON_REMINDED me ] [SL:DATE_TIME on Friday ] ]'}
 _,_,ranges,_=abstract(source)
 assert binding_family(source['utterance'],'request_clarification',ranges)==binding_family('Remind me {v}','request_clarification')

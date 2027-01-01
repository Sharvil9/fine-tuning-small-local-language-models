"""Focused native-boundary and source-alignment regressions; no model loading."""
import importlib.util
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
def module(name):
 spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
runtime=module('functiongemma_m22');converter=module('prepare_functiongemma_m22')
CALL='<start_function_call>call:draft_reminder{task:<escape>call Alex<escape>,when:<escape>at 7:30<escape>}<end_function_call>'
@pytest.mark.parametrize('bad',[CALL+CALL,'Here: '+CALL,CALL+' done','```'+CALL+'```',CALL.replace('when:', 'task:')])
def test_ambiguous_native_rejected(bad):assert runtime.native(bad)[0] is None

def test_unfinished_and_ungrounded():
 assert runtime.native(CALL,'length')[0] is None
 call,_=runtime.native(CALL);assert runtime.validate(call,'Remind me at 7:30 to call Alex')==[]
 assert 'ungrounded_value' in runtime.validate(call,'Remind me to call Sam')

def test_full_alignment_preserves_punctuation_and_case():
 row={'utterance':'Remind me at 7:30 to call Alex.','semantic_parse':'[IN:CREATE_REMINDER Remind [SL:PERSON_REMINDED me ] [SL:DATE_TIME at 7 : 30 ] to [SL:TODO call Alex ] . ]'}
 assert converter.convert(0,row)['arguments']=={'when':'at 7:30','task':'call Alex'}

@pytest.mark.parametrize('parse',[ '[IN:CREATE_REMINDER Remind me to [SL:TODO call Sam ] ]', '[IN:CREATE_REMINDER Remind me to [SL:TODO [IN:GET_TODO call Alex ] ] ]'])
def test_alignment_or_nesting_rejected(parse):
 with pytest.raises(ValueError):converter.convert(0,{'utterance':'Remind me to call Alex','semantic_parse':parse})

def test_bulk_removal_rejected():
 with pytest.raises(ValueError):converter.convert(0,{'utterance':'Delete all reminders','semantic_parse':'[IN:DELETE_REMINDER Delete [SL:AMOUNT all ] reminders ]'})


def test_two_optional_only_calls_rejected_by_corrected_scorer():
 import sys
 sys.path.insert(0,str(ROOT/'scripts'))
 from score_functiongemma_m22 import native
 single='<start_function_call>call:find_reminders{when:<escape>today<escape>}<end_function_call>'
 assert native(single)[0] is not None
 assert native(single+single)[0] is None

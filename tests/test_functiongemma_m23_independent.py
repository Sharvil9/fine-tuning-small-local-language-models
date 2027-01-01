"""Independent scorer parity on hand-checked supported/negative boundary fixtures."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import functiongemma_m23 as m
import score_functiongemma_m23_independent as independent

def test_hand_checked_counts_include_invalid_raw_activation():
 rows=[{'source_id':'a','text':'Call me tomorrow','operation':'draft_reminder','arguments':{'task':'Call me','when':'tomorrow'},'source_kind':'constructed'}, {'source_id':'b','text':'Play radio','operation':'unsupported_request','arguments':{},'source_kind':'constructed'}, {'source_id':'c','text':'Remind me','operation':'request_clarification','arguments':{'field':'task'},'source_kind':'constructed'}]
 raws=['<start_function_call>call:draft_reminder{task:<escape>Call me<escape>,when:<escape>tomorrow<escape>}<end_function_call>','<start_function_call>call:find_reminders{}<end_function_call><start_function_call>call:unsupported_request{}<end_function_call>','<start_function_call>call:request_clarification{field:<escape>task<escape>}<end_function_call>']
 ps=[{'source_id':r['source_id'],'raw':raw,'finish':'stop','variant':'common'} for r,raw in zip(rows,raws)]
 c,values=independent.counts(rows,ps);primary=m.metrics(rows,ps)
 assert values==[1,0,1] and c['joint']==2 and c['false_activation']==1 and c['accepted_false_activation']==0
 for k,v in c.items():assert primary.get(k,0)==v

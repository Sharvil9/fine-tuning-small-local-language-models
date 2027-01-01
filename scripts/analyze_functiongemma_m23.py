"""Auditable multi-tag diagnostics on saved M22 failures, not new model evaluation."""
import collections,difflib,json,re,sys
from pathlib import Path
from score_functiongemma_m22 import native
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'runs/functiongemma-m22';OUT=ROOT/'runs/functiongemma-m23'
def words(s):return re.findall(r"\w+",s.casefold())
def boundary(s):
 w=words(s)
 while w and w[0] in {'on','at','by','for','the','a','an','to','about','regarding','of','from','in'}:w.pop(0)
 return w

def main():
 rows=json.loads((OLD/'data-v2/comparison.json').read_text());items=[]
 for i,row in enumerate(rows):
  p=json.loads((OLD/f'predictions/adapted-1500/comparison/{i:04d}.json').read_text());call,err=native(p['raw'],p['finish']);tags=[];gold=row['arguments'];hyp=call['arguments'] if call else {}
  if call and call['operation']==row['operation'] and hyp==gold:continue
  if not call:tags.append('invalid_syntax_or_structure')
  elif call['operation']!=row['operation']:tags.append('incorrect_function_selection')
  for k in ['task','when']:
   label='task' if k=='task' else 'temporal'
   if k in gold and k not in hyp:tags.append('missing_'+label)
   if k in hyp and k not in gold:tags.append('extra_argument')
   if k in hyp and hyp[k] not in row['text']:tags.append('ungrounded_values')
   if k in gold and k in hyp and gold[k]!=hyp[k]:
    other='when' if k=='task' else 'task'
    if hyp[k]==gold.get(other):tags.append('task_temporal_confusion')
    if boundary(hyp[k])==boundary(gold[k]):tags.append('semantically_plausible_reference_span_difference')
    if hyp[k] in gold[k] or gold[k] in hyp[k] or difflib.SequenceMatcher(None,words(hyp[k]),words(gold[k])).ratio()>=.5:tags.append('incorrect_'+label+'_boundary')
    else:tags.append('other_genuine_semantic_error_candidate')
    if gold[k].rstrip().endswith(',') or re.search(r"\b(?:reminder|remind)\b",gold[k],re.I):tags.append('potential_annotation_or_conversion_defect_review')
  priority=['invalid_syntax_or_structure','incorrect_function_selection','missing_task','missing_temporal','task_temporal_confusion','semantically_plausible_reference_span_difference','incorrect_task_boundary','incorrect_temporal_boundary','ungrounded_values','extra_argument','other_genuine_semantic_error_candidate']
  tags=sorted(set(tags))
  wholly_plausible=bool(call and call['operation']==row['operation'] and set(gold)==set(hyp) and all(boundary(hyp[k])==boundary(v) for k,v in gold.items()))
  primary=next((x for x in priority if x in tags and (x!='semantically_plausible_reference_span_difference' or wholly_plausible)),'other_genuine_semantic_error_candidate')
  if row['source_id']=='train:72783':tags.append('potential_annotation_or_conversion_defect_review')
  items.append({'source_id':row['source_id'],'operation':row['operation'],'primary':primary,'tags':tags,'reference':gold,'prediction':call,'text':row['text'],'raw':p['raw'],'judgment_status':'Rule-based objective tags; plausible/defect tags are review candidates, not independent semantic truth.'})
 assert len(items)==111
 counts={op:{'failures':sum(x['operation']==op for x in items),'primary':dict(collections.Counter(x['primary'] for x in items if x['operation']==op)),'tags':dict(collections.Counter(t for x in items if x['operation']==op for t in x['tags']))} for op in ['draft_reminder','find_reminders','preview_removal']}
 (OUT/'failure-taxonomy.json').write_text(json.dumps({'cases':items,'counts_by_operation':counts,'total':111,'rule':'non-exclusive tags; one priority cause; semantic judgments provisional; no M22 reference changes','training_exclusion':'Every M22 selection/comparison source/template reserved; no derived paraphrases'},indent=2)+'\n')
 review=[]
 for op in counts:
  cases=[x for x in items if x['operation']==op];review.extend(cases[:5]);review.extend([x for x in cases if 'semantically_plausible_reference_span_difference' in x['tags']][:3])
 (OUT/'failure-review.json').write_text(json.dumps(review,indent=2)+'\n');print(json.dumps(counts))
if __name__=='__main__':main()

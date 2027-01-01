"""Private M23 corpus: reserve fresh families first, then select one training pass."""
import collections,hashlib,json,random,re
from pathlib import Path
import pyarrow.parquet as pq
from prepare_functiongemma_m22 import key,normchars,parse
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT/'runs/functiongemma-m22';R=ROOT/'runs/functiongemma-m23';D=R/'data'
POS=['draft_reminder','find_reminders','preview_removal']
def read(p):return json.loads(p.read_text())
def save(p,o):p.write_text(json.dumps(o,indent=2)+'\n')
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def abstract(row):
 tree,leaves=parse(row['semantic_parse']);flat,pos=normchars(row['utterance']);cursor=0;spans=[]
 for word in leaves:
  w,_=normchars(word)
  if not w or flat[cursor:cursor+len(w)]!=w:raise ValueError('alignment')
  spans.append((pos[cursor],pos[cursor+len(w)-1]+1));cursor+=len(w)
 if cursor!=len(flat):raise ValueError('alignment')
 template=row['utterance'];values={};ranges=[]
 for c in tree['children']:
  if c['start']==c['end']:raise ValueError('empty')
  a,b=spans[c['start']][0],spans[c['end']-1][1];ranges.append((a,b,c['label'][3:]));values.setdefault(c['label'][3:],[]).append(row['utterance'][a:b])
 for a,b,label in sorted(ranges,reverse=True):template=template[:a]+' SLOT_'+label+' '+template[b:]
 group=digest(tree['label'][3:]+':'+key(template));return tree,values,ranges,group
DATE_WORDS=set('on at for by in before after from until to this next last today tomorrow tonight yesterday morning afternoon evening night noon midnight am pm hour hours minute minutes day days week weeks month months year years a an the of and or half quarter past o clock one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty sixty seventy ninety hundred first second third fourth fifth sixth seventh eighth ninth tenth monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec'.split())
FILLER=set('remind reminder reminders me my i set create add a an the up please for on at to delete remove cancel erase get rid of have one that this it other some which unspecified about with no task given yet can could you would will want need do all any from scheduled schedule existing today tomorrow'.split())
def safe_clarify(row,tree,values,ranges):
 if tree['label'] not in {'IN:CREATE_REMINDER','IN:DELETE_REMINDER'}:return False
 if any(c['children'] or c['label'] not in {'SL:PERSON_REMINDED','SL:DATE_TIME'} for c in tree['children']):return False
 if not re.search(r'\bremind(?:er|ers)?\b',row['utterance'],re.I):return False
 if any(key(v) not in {'me','my','i','myself','mine'} for v in values.get('PERSON_REMINDED',[])):return False
 for v in values.get('DATE_TIME',[]):
  if any(w not in DATE_WORDS and not re.fullmatch(r'\d+(?:st|nd|rd|th)?',w) for w in re.findall(r'\w+',v.casefold())):return False
 residual=row['utterance']
 for a,b,_ in sorted(ranges,reverse=True):residual=residual[:a]+' '+residual[b:]
 return all(w in FILLER for w in re.findall(r'\w+',residual.casefold()))
def binding_family(text,operation,ranges=()):
 for a,b,label in sorted(ranges,reverse=True):
  field='WHEN' if 'DATE_TIME' in label else 'TASK' if 'TODO' in label else 'PERSON' if label=='PERSON_REMINDED' else label
  text=text[:a]+' SLOT_'+field+' '+text[b:]
 text=text.replace('{v}',' SLOT_WHEN ')
 text=re.sub(r'\b(?:me|my|i|myself|mine)\b',' SLOT_PERSON ',text,flags=re.I)
 return digest(operation+':'+key(text))
def main():
 D.mkdir(exist_ok=False);rng=random.Random(42);old={s:read(OLD/'data-v2'/f'{s}.json') for s in ['train','selection','comparison']};exposed={x['group'] for s in ['selection','comparison'] for x in old[s]};old_train_groups={x['group'] for x in old['train']};old_train_ids={x['source_id'] for x in old['train']};old_seen_texts={key(x['text']) for s in old for x in old[s]};reject=collections.Counter()
 def old_binding(x):
  _,_,intervals,_=abstract({'utterance':x['text'],'semantic_parse':x['source_parse']});return binding_family(x['text'],x['operation'],intervals)
 exposed_binding={old_binding(x) for s in ['selection','comparison'] for x in old[s]};old_train_binding={old_binding(x) for x in old['train']}
 positives=[]
 for x in read(OLD/'data-v2/pool.json'):
  if x['group'] in exposed:reject['M22_exposed_family']+=1;continue
  task=x['arguments'].get('task','');outside=x['text'].replace(task,' ',1) if task else x['text']
  if not x['arguments'].get('when') and re.search(r'\b(?:tomorrow|today|tonight|yesterday|later|next week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|\b(?:in|after|for)\s+(?:\d+|one|two|three|four|five|six|ten|twenty|thirty|forty|sixty)\s+(?:minutes?|hours?|days?|weeks?)\b|\b\d{1,2}:\d{2}\b|\b\d+\s*(?:am|pm)\b',outside,re.I):reject['obvious_unannotated_time_quarantine']+=1;continue
  if task.endswith((',',';')):reject['task_boundary_punctuation_quarantine']+=1;continue
  _,_,intervals,_=abstract({'utterance':x['text'],'semantic_parse':x['source_parse']})
  if binding_family(x['text'],x['operation'],intervals) in exposed_binding:reject['M22_unified_exposed_family']+=1;continue
  positives.append({**x,'source_kind':'natural_TOPv2_train','source_family':x['group'],'group':binding_family(x['text'],x['operation'],intervals)})
 # Natural negative outcomes use only training source, preserving full source labels.
 raw=pq.read_table(next((OLD/'raw').glob('train*.parquet'))).to_pylist();duplicates=collections.Counter(key(x['utterance']) for x in raw);held=set()
 for split in ['eval','test']:held.update(key(x) for x in pq.read_table(next((OLD/'raw').glob(split+'*.parquet')),columns=['utterance']).column('utterance').to_pylist())
 negatives=[]
 for i,row in enumerate(raw):
  if row['domain']!='reminder' or duplicates[key(row['utterance'])]>1 or key(row['utterance']) in held:continue
  try:tree,values,ranges,g=abstract(row)
  except ValueError:continue
  if g in exposed or key(row['utterance']) in old_seen_texts:continue
  root=tree['label'][3:]
  if root.startswith('UPDATE_REMINDER'):
   if not re.search(r'\b(?:change|modify|reschedule|update|rename|move|postpone|delay|edit|adjust|replace|switch)\b|\badd to\b|\bpush back\b|\bbring forward\b',row['utterance'],re.I):continue
   op='unsupported_request';args={}
  elif safe_clarify(row,tree,values,ranges):op='request_clarification';args={'field':'task'}
  else:continue
  negatives.append({'source_id':f'train:{i}','text':row['utterance'],'operation':op,'arguments':args,'group':binding_family(row['utterance'],op,ranges),'source_family':g,'source_kind':'natural_TOPv2_train_negative_contract','source_parse':row['semantic_parse']})
 natural=positives+negatives;natural_keys={key(x['text']) for x in natural}|old_seen_texts|held
 spec=read(R/'synthetic-spec.json');synthetic={s:[] for s in ['train','selection','comparison']}
 for split in synthetic:
  for category,op in [('clarification','request_clarification'),('unsupported','unsupported_request')]:
   for family,template in enumerate(spec[category][split]):
    pattern,field=template if isinstance(template,list) else (template,None)
    vals=spec['values'][split][:5]
    # Self-description questions need no arbitrary date appended.
    if 'model are you' in pattern or 'limitations for' in pattern:
     pattern=pattern.replace(' {v}','').replace(' for.','.');vals=['']
    for j,v in enumerate(vals):
     text=pattern.format(v=v)
     if key(text) in natural_keys:reject['constructed_text_collision']+=1;continue
     synthetic[split].append({'source_id':f'constructed:{split}:{category}:{family}:{j}','text':text,'operation':op,'arguments':{'field':field} if field else {},'group':binding_family(pattern,op),'source_family':f'constructed:{split}:{category}:{family}','generation_template_sha256':digest(category+':'+key(pattern)),'source_kind':'agent_constructed','generation_method':'private declarative templates; split-separated template/value families; no model predictions used'})
 used_groups=set();splits={s:[] for s in synthetic}
 def choose(pool,n):
  groups=collections.defaultdict(list)
  for row in pool:
   if row['group'] not in used_groups:groups[row['group']].append(row)
  names=sorted(groups);rng.shuffle(names);chosen=[]
  for g in names:
   if len(chosen)>=n:break
   used_groups.add(g);values=groups[g];rng.shuffle(values);chosen.extend(values[:n-len(chosen)])
  return chosen
 # Reserve evaluation BEFORE selecting further training. No M22 trained family in eval.
 fresh=[x for x in natural if x['source_family'] not in old_train_groups and x['group'] not in old_train_binding|exposed_binding]
 for split,counts in [('comparison',[140,160,100]),('selection',[35,40,25])]:
  for op,n in zip(POS,counts):
   chosen=choose([x for x in fresh if x['operation']==op],n);assert len(chosen)==n,(op,split,len(chosen));splits[split]+=chosen
  for op in ['unsupported_request','request_clarification']:
   syn=[x for x in synthetic[split] if x['operation']==op];splits[split]+=syn;used_groups.update(x['group'] for x in syn)
   n=(100 if split=='comparison' else 50)-len(syn);chosen=choose([x for x in fresh if x['operation']==op],n)
   splits[split]+=chosen
 # Source-ID unique positive training, balanced by operation and argument shape.
 for op,n in zip(POS,[1100,1000,900]):
  rows=[x for x in positives if x['operation']==op and x['group'] not in used_groups];strata=collections.defaultdict(list)
  for row in rows:strata[tuple(sorted(row['arguments']))].append(row)
  for v in strata.values():rng.shuffle(v)
  chosen=[];order=[('task','when'),('task',),('when',),()]
  while len(chosen)<n and any(strata.values()):
   for shape in order:
    for _ in range(2 if shape==('task','when') else 1):
     if strata[shape] and len(chosen)<n:chosen.append(strata[shape].pop())
  splits['train']+=chosen
 for op in ['unsupported_request','request_clarification']:
  syn=[x for x in synthetic['train'] if x['operation']==op and x['group'] not in used_groups];eligible=[x for x in negatives if x['operation']==op and x['group'] not in used_groups];rng.shuffle(eligible)
  limit=400-len(syn);splits['train']+=eligible[:limit]+syn
 # Never let a partial natural-family allocation leak through synthetic text duplicates.
 texts=set();ids=set()
 for split in ['comparison','selection','train']:
  clean=[]
  for row in splits[split]:
   k=key(row['text'])
   if k in texts or row['source_id'] in ids:reject['final_duplicate_guard']+=1;continue
   texts.add(k);ids.add(row['source_id']);clean.append(row)
  rng.shuffle(clean);splits[split]=clean;save(D/(split+'.json'),clean)
 for a,b in [('train','selection'),('train','comparison'),('selection','comparison')]:assert not ({x['group'] for x in splits[a]} & {x['group'] for x in splits[b]})
 for split in ['selection','comparison']:assert all(x['source_family'] not in old_train_groups|exposed for x in splits[split] if x['source_kind'].startswith('natural'))
 assert all(x['source_family'] not in exposed for x in splits['train'] if x['source_kind'].startswith('natural'))
 training=splits['train'];neg=sum(x['operation'] not in POS for x in training);assert 3000<=len(training)<=4500 and .15<=neg/len(training)<=.25,(len(training),neg)
 distribution={s:{'n':len(v),'operations':dict(collections.Counter(x['operation'] for x in v)),'origin':dict(collections.Counter(x['source_kind'] for x in v)),'argument_shapes':dict(collections.Counter(','.join(sorted(x['arguments'])) or 'none' for x in v)),'families':len({x['group'] for x in v})} for s,v in splits.items()}
 summary={'remaining_positive_pool':len(positives),'natural_negative_pool':dict(collections.Counter(x['operation'] for x in negatives)),'distribution':distribution,'M22_training_records_reused':sum(x['source_id'] in old_train_ids for x in training),'negative_training_fraction':neg/len(training),'exclusions':dict(reject),'source':'PinnedTOPv2training only plus private agent-authored synthetic spec','family_disjoint':True,'evaluation_reserved_before_training_selection':True,'M22_exposed_families_excluded':len(exposed),'quality':'Conservative pre-prediction quarantine of obvious unannotated times and comma-terminatedtasks; no source record or M22 reference altered. Other natural annotation inconsistencies remain.'}
 save(D/'preparation.json',summary);save(D/'natural-negative-pool.json',negatives)
 review=[]
 for op in POS+['unsupported_request','request_clarification']:
  examples=[x for x in training if x['operation']==op];review+=rng.sample(examples,min(6,len(examples)))
 save(D/'owner-review.json',review);print(json.dumps(summary))
if __name__=='__main__':main()

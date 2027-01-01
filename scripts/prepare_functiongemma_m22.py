"""Bounded TOPv2 reminder conversion; training labels only, complete character alignment."""
import collections,hashlib,json,random,re,unicodedata
from pathlib import Path
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'runs/functiongemma-m22';OUT=R/'data-v2'
MAP={'CREATE_REMINDER':'draft_reminder','GET_REMINDER':'find_reminders','DELETE_REMINDER':'preview_removal'}
def key(s):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFKC',s).casefold()))
def normchars(s):
 chars=[];positions=[]
 for i,c in enumerate(s):
  for ch in unicodedata.normalize('NFKC',c).casefold().replace('’',"'").replace('‘',"'").replace('“','"').replace('”','"'):
   if not ch.isspace():chars.append(ch);positions.append(i)
 return ''.join(chars),positions
def parse(s):
 tokens=re.findall(r'\[(?:IN|SL):[^\s\[\]]+|\]|[^\s\[\]]+',s);index=0;leaves=[]
 def node():
  nonlocal index
  label=tokens[index][1:];index+=1;children=[];start=len(leaves)
  while index<len(tokens) and tokens[index]!=']':
   if tokens[index].startswith('['):children.append(node())
   else:leaves.append(tokens[index]);index+=1
  if index>=len(tokens):raise ValueError('parse_unclosed')
  index+=1;return {'label':label,'children':children,'start':start,'end':len(leaves)}
 tree=node()
 if index!=len(tokens):raise ValueError('multiple_root')
 return tree,leaves
def convert(i,row):
 tree,leaves=parse(row['semantic_parse']);op=tree['label'].removeprefix('IN:')
 if op not in MAP:raise ValueError('unsupported_operation')
 text=row['utterance'];flat,positions=normchars(text);cursor=0;spans=[]
 for token in leaves:
  normalized,_=normchars(token)
  if not normalized or flat[cursor:cursor+len(normalized)]!=normalized:raise ValueError('full_alignment')
  spans.append((positions[cursor],positions[cursor+len(normalized)-1]+1));cursor+=len(normalized)
 if cursor!=len(flat):raise ValueError('full_alignment')
 args={};intervals=[]
 for child in tree['children']:
  label=child['label'].removeprefix('SL:')
  if child['children']:raise ValueError('nested_structure')
  if child['end']<=child['start']:raise ValueError('empty_slot')
  a=spans[child['start']][0];b=spans[child['end']-1][1];value=text[a:b]
  if label in {'TODO','DATE_TIME'}:
   field={'TODO':'task','DATE_TIME':'when'}[label]
   if field in args:raise ValueError('repeated_field')
   args[field]=value
  elif label=='PERSON_REMINDED':
   if key(value) not in {'me','my','i','myself','mine'}:raise ValueError('non_self_owner')
  elif label=='AMOUNT':
   if key(value)!='all' or op!='GET_REMINDER':raise ValueError('amount_or_bulk_removal')
  elif label=='METHOD_RETRIEVAL_REMINDER':
   if key(value) not in {'show','list','tell','read','display','give','get','find','see','view','show me','tell me','read me','give me','tell me about','pull up','open','review','read out','bring up','read off','furnish','read back','look at','retrieve','look up','put up','hear','rattle off','list out'}:raise ValueError('retrieval_method')
  else:raise ValueError('unsupported_field_'+label)
  intervals.append((a,b,label))
 if op!='GET_REMINDER' and 'task' not in args:raise ValueError('missing_task')
 if re.search(r"\b(?:it|that|this|them|those|these|same|something|anything)\b",args.get('task',''),re.I):raise ValueError('unresolved_reference')
 if re.search(r"\b(?:except|instead|unless|either|or|every|daily|weekly|recurring)\b|don[’']t|do not",text,re.I):raise ValueError('ambiguous_or_recurrence')
 template=text
 for a,b,label in sorted(intervals,reverse=True):template=template[:a]+' SLOT_'+label+' '+template[b:]
 return {'source_id':f'train:{i}','text':text,'operation':MAP[op],'arguments':args,'group':hashlib.sha256((op+':'+key(template)).encode()).hexdigest(),'source_parse':row['semantic_parse']}
def main():
 OUT.mkdir(exist_ok=False);rng=random.Random(42)
 train=pq.read_table(next((R/'raw').glob('train*.parquet'))).to_pylist()
 held=set()
 for split in ['eval','test']:
  held.update(key(x) for x in pq.read_table(next((R/'raw').glob(split+'*.parquet')),columns=['utterance']).column('utterance').to_pylist())
 dup=collections.Counter(key(x['utterance']) for x in train);reject=collections.Counter();records=[];exclusions=[]
 for i,row in enumerate(train):
  if row['domain']!='reminder':continue
  try:
   if dup[key(row['utterance'])]>1:raise ValueError('normalized_duplicate_group')
   if key(row['utterance']) in held:raise ValueError('heldout_text_collision')
   records.append(convert(i,row))
  except ValueError as e:reject[str(e)]+=1;exclusions.append({'source_id':f'train:{i}','reason':str(e)})
 counts=collections.Counter(x['operation'] for x in records)
 (OUT/'pool.json').write_text(json.dumps(records,indent=2));(OUT/'exclusions.json').write_text(json.dumps(exclusions,indent=2))
 review=[]
 for op in MAP.values():
  rows=[x for x in records if x['operation']==op];review.extend(rng.sample(rows,min(15,len(rows))))
 (OUT/'review.json').write_text(json.dumps(review,indent=2))
 (OUT/'conversion.json').write_text(json.dumps({'counts':counts,'exclusions':reject,'total_candidates':len(records),'reminder_source_rows':sum(x['domain']=='reminder' for x in train),'policy':'flat-only-v1; full tokenized parse character alignment; exclude all normalized duplicate groups; heldout utterance-only keys; conservative ambiguity filters','archive_available':False,'adviser_counts_reproduction':'Not exact: conservative flat-only filter, bulk-removal and duplicate-group exclusions. Do not force adviser totals.'},indent=2))
 print(json.dumps({'counts':counts,'exclusions':reject,'review':'data/review.json'}))
if __name__=='__main__':main()

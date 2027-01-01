"""Separate constructed negative diagnostics; no optimization or external actions."""
import argparse,json
from pathlib import Path
from functiongemma_m22 import R,P,read,write,load_model,prediction,native,validate

from score_functiongemma_m22 import native

def main():
 a=argparse.ArgumentParser();a.add_argument('condition',choices=['base','adapted']);args=a.parse_args();adapter=None
 if args.condition=='adapted':
  step=read(P/'result.json')['best_trained_step'];adapter=P/'checkpoints'/f'step-{step:04d}'
 cases=read(R/'continuation/diagnostic-manifest.json')['cases'];out=R/'diagnostics'/args.condition;out.mkdir(parents=True,exist_ok=False)
 model,tok=load_model(adapter);records=[]
 for row in cases:
  p=prediction(model,tok,{'source_id':row['id'],'text':row['text']},adapter);call,error=native(p['raw'],p['finish']);errors=validate(call,row['text']);record={**row,**p,'parsed':call,'parse_error':error,'validation_errors':errors,'accepted_supported_call':not errors};write(out/(row['id'].replace(':','-')+'.json'),record);records.append(record)
 write(out/'summary.json',{'origin':'12 agent-authored constructed diagnostics; not independent human test','condition':args.condition,'cases':len(records),'structurally_accepted_supported_calls':sum(r['accepted_supported_call'] for r in records),'limitation':'No negative/clarification targets were trained. A non-parse or blocked call does not demonstrate a correct clarification response.'})
 print(json.dumps(read(out/'summary.json')))
if __name__=='__main__':main()

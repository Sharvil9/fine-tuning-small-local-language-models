"""Live pretrained/M23/M24 comparison. Native outputs never execute actions."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',nargs='?');parser.add_argument('--example',type=int,choices=range(7))
    parser.add_argument('--list-examples',action='store_true')
    args=parser.parse_args();reference=None
    if args.list_examples:
        cases=json.loads((ROOT/'configs/m24-demo-cases.json').read_text())['examples']
        print(json.dumps([{'index':i,**case} for i,case in enumerate(cases)],indent=2));return
    if args.example is not None:
        case=json.loads((ROOT/'configs/m24-demo-cases.json').read_text())['examples'][args.example]
        text=case['text'];reference=case['reference']
    else:text=args.text or input('Reminder request: ')
    if not text.strip():parser.error('enter a nonempty reminder request')
    outputs={}
    for condition,name in [('A','pretrained'),('B','M23'),('C','M24')]:
        started=time.time()
        result=subprocess.run(['rtk','proxy',sys.executable,str(ROOT/'scripts/functiongemma_m24.py'),'demo','--condition',condition,'--text',text],
            cwd=ROOT,capture_output=True,text=True,check=True,timeout=90)
        value=json.loads(result.stdout);value['condition_calendar_seconds_including_load']=time.time()-started
        value['generation_seconds']=value.pop('seconds')
        value['artifact_status']='pretrained_reference' if condition=='A' else 'M23_reference'
        if condition=='C':
            selected=json.loads((ROOT/'runs/functiongemma-m24/pilot/result.json').read_text())
            assert value['adapter_sha256']==selected['adapter_sha256']
            value['artifact_status']=selected['selection_status'];value['selected_M24_step']=selected['selected_step']
        if reference:
            from functiongemma_m24 import exact
            value['strict_demo_reference_match']=bool(exact({'text':text,**reference},value))
        outputs[name]=value
    print(json.dumps({'request':text,'reference':reference,'reference_provenance':'Predeclared agent-authored demonstration, not independent benchmark' if reference else None,
        'outputs':outputs,'differences':{name:v['parsed'] for name,v in outputs.items()},
        'semantic_correctness':'Scored only against the displayed authored demo reference' if reference else 'Unscored; structural validity is not semantic correctness',
        'effects':'None. No reminder, calendar, deletion or embedded task executes.'},indent=2))


if __name__=='__main__':main()

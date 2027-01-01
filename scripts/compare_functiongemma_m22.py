"""Live sequential pretrained/adapted reminder interpretation; no actions."""
import argparse,json,subprocess,sys,time
from pathlib import Path
from score_functiongemma_m22 import native
from functiongemma_m22 import validate
ROOT=Path(__file__).resolve().parents[1]
def main():
 a=argparse.ArgumentParser(description=__doc__);a.add_argument('text',nargs='?');args=a.parse_args();text=args.text or input('Reminder request: ')
 result=json.loads((ROOT/'runs/functiongemma-m22/pilot/result.json').read_text());adapter=ROOT/'runs/functiongemma-m22/pilot/checkpoints'/f"step-{result['best_trained_step']:04d}"
 outputs={}
 for label,extra in [('pretrained',[]),('adapted',['--adapter',str(adapter)])]:
  started=time.monotonic()
  p=subprocess.run(['rtk','proxy',sys.executable,str(ROOT/'scripts/functiongemma_m22.py'),'demo','--text',text,*extra],cwd=ROOT,text=True,capture_output=True,check=True)
  outputs[label]=json.loads(p.stdout)
  call,error=native(outputs[label]['raw'],outputs[label]['finish'])
  outputs[label]['parsed']=call;outputs[label]['parse_error']=error;outputs[label]['validation']=validate(call,text)
  outputs[label]['condition_seconds_including_load']=time.monotonic()-started
  outputs[label]['generation_seconds']=outputs[label].pop('seconds')
  outputs[label].pop('prompt_ids',None)  # token vectors remain in frozen benchmark artifacts
 print(json.dumps({'request':text,'outputs':outputs,'interpretation_only':True,'correctness':'Unscored without independent reference; validation does not imply semantic correctness.'},indent=2))
if __name__=='__main__':main()

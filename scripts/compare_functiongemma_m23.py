"""Live sequential A/B/C comparison; never executes generated function calls."""
import argparse,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('text',nargs='?');args=parser.parse_args();text=args.text or input('Reminder request: ');outputs={}
 for condition,name in [('A','pretrained'),('B','M22'),('C','M23')]:
  started=time.monotonic();result=subprocess.run(['rtk','proxy',sys.executable,str(ROOT/'scripts/functiongemma_m23.py'),'demo','--condition',condition,'--text',text],cwd=ROOT,capture_output=True,text=True,check=True)
  value=json.loads(result.stdout);value['condition_seconds_including_load']=time.monotonic()-started;value['generation_seconds']=value.pop('seconds');outputs[name]=value
 differences={'operation':{name:value['parsed']['operation'] if value['parsed'] else None for name,value in outputs.items()},'arguments':{name:value['parsed']['arguments'] if value['parsed'] else None for name,value in outputs.items()}}
 print(json.dumps({'request':text,'outputs':outputs,'differences':differences,'semantic_correctness':'Unscored without independent reference; structural validity is not semantic correctness.','execution':'No external or embedded task actions.'},indent=2))
if __name__=='__main__':main()

"""Local FunctionGemma comparison, preview and private human review application."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit,parse_qs
from .adaptation_lab import LabHandler
from .functiongemma_runtime import ROOT, VARIANTS, MODEL_ID, REVISION, JUDGMENTS, OPERATIONS, exclusive, worker, native
from .functiongemma_reviews import ReviewStore, clean_text
from supervise_nlu_release import CalendarDeadline

APP_ROOT=ROOT/"runs/functiongemma-lab"
ACTIVE=set()
ACTIVE_LOCK=threading.Lock()


class ResourceStop(RuntimeError):
    pass


def run_isolated(model_id,text,phase):
    runtime=APP_ROOT/"runtime";runtime.mkdir(parents=True,exist_ok=True,mode=0o700)
    log=runtime/(uuid.uuid4().hex+".resources.jsonl")
    command=["rtk","proxy",sys.executable,str(ROOT/"scripts/supervise_nlu_release.py"),"--log",str(log),"--seconds","90","--rss-gib","12",
        "rtk","proxy",sys.executable,str(ROOT/"scripts/run_functiongemma_lab.py"),"--worker",model_id]
    clock=CalendarDeadline(95);result=error=None;started=time.monotonic()
    with tempfile.TemporaryFile(dir=runtime) as stderr:
        process=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,start_new_session=True,
            env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"})
        with ACTIVE_LOCK:ACTIVE.add(process.pid)
        try:
            process.stdin.write(json.dumps({"text":text}).encode());process.stdin.close()
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout,selectors.EVENT_READ);pending=b""
                while selector.get_map():
                    clock.assert_open()
                    for key,_ in selector.select(.2):
                        chunk=os.read(key.fileobj.fileno(),65536)
                        if not chunk:selector.unregister(key.fileobj);continue
                        pending+=chunk
                        if len(pending)>2_000_000:raise ValueError("Model worker response exceeded its bound.")
                        while b"\n" in pending:
                            line,pending=pending.split(b"\n",1)
                            try:event=json.loads(line)
                            except (ValueError,UnicodeError):continue
                            if event.get("event")=="phase":phase(event["phase"])
                            elif event.get("event")=="result":result=event["result"];phase("validating")
                            elif event.get("event")=="error":error=event["error"]
                process.wait(timeout=3)
            summary_path=log.with_name(log.name+".summary.json")
            summary=json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if summary.get("stop_reason"):raise ResourceStop("Inference stopped: "+summary["stop_reason"])
            if process.returncode or result is None:
                raise ValueError(error or "The model worker exited without a prediction. Check pinned local assets and retry.")
            if result["model_id"]!=model_id or result["model_revision"]!=REVISION or result["adapter_sha256"]!=VARIANTS[model_id]["sha256"] or result["generation"]!=native.GEN:
                raise ValueError("Model identity or decoding mismatch. This result cannot be compared.")
            result["timing"]["process_seconds"]=time.monotonic()-started
            result["process_started_monotonic"]=started;result["process_finished_monotonic"]=time.monotonic()
            return result
        finally:
            if process.poll() is None:
                try:os.killpg(process.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:process.wait(timeout=25)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=5)
            with ACTIVE_LOCK:ACTIVE.discard(process.pid)


class Comparisons:
    def __init__(self,store,runner=run_isolated):
        self.store=store;self.runner=runner;self.busy=threading.Lock();self.lock=threading.Lock();self.jobs={};self.closed=False

    def submit(self,body):
        if not isinstance(body,dict) or set(body)-{"text","models","review_id"}:raise ValueError("Expected text, selected models and optional review ID.")
        text=clean_text(body.get("text"),required=True);models=body.get("models",["m23","m24"])
        if not isinstance(models,list) or not 1<=len(models)<=3 or any(not isinstance(x,str) or x not in VARIANTS for x in models) or len(set(models))!=len(models):
            raise ValueError("Select one, two or three distinct approved models.")
        review_id=body.get("review_id")
        if review_id:
            record=self.store.get(review_id)
            if record["text"]!=text:raise ValueError("The saved review command is immutable; add a new review to change it.")
            if any(m in run["models"] for run in record["runs"] for m in models):raise ValueError("A selected model already has an attempt in this review. Select an untested model or start a new review.")
        if self.closed:raise ValueError("The server is shutting down.")
        if not self.busy.acquire(blocking=False):raise BlockingIOError("A comparison is already running. Wait for it to finish.")
        lease=exclusive(APP_ROOT/"inference.lock");entered=False
        try:
            lease.__enter__()
            entered=True
            job={"id":uuid.uuid4().hex,"status":"running","text":text,"review_id":review_id,"started_at":time.time(),
                "conditions":[{"model_id":x,"phase":"waiting"} for x in models]}
            if review_id:self.store.start_run(review_id,job["id"],models)
            with self.lock:
                self.jobs={k:v for k,v in self.jobs.items() if time.time()-v.get("finished_at",time.time())<900}
                self.jobs[job["id"]]=job
            threading.Thread(target=self._run,args=(job,lease),daemon=True).start()
            return job["id"]
        except Exception:
            if entered:lease.__exit__(*sys.exc_info())
            self.busy.release();raise

    def _run(self,job,lease):
        failed=False
        try:
            first=None
            for condition in job["conditions"]:
                def phase(value):
                    with self.lock:condition["phase"]=value
                if self.closed:raise ResourceStop("Server shutdown interrupted the comparison.")
                phase("verifying")
                try:
                    result=self.runner(condition["model_id"],job["text"],phase)
                    identity=(result["prompt_sha256"],result["model_revision"],result["generation"])
                    if first is not None and identity!=first:raise ResourceStop("Prompt-token or generation mismatch; comparison stopped.")
                    first=identity
                    with self.lock:condition.update(phase="complete",result=result)
                    if job["review_id"]:self.store.add_prediction(job["review_id"],job["id"],condition["model_id"],result)
                    else:self.store.mark_exposed(job["text"])
                except Exception as exc:
                    failed=True;message=str(exc)[:600]
                    with self.lock:condition.update(phase="error",error=message)
                    if job["review_id"]:self.store.add_prediction(job["review_id"],job["id"],condition["model_id"],error=message)
                    if isinstance(exc,ResourceStop):
                        for remaining in job["conditions"]:
                            if remaining["phase"]=="waiting":remaining.update(phase="blocked",error="A prior condition stopped the comparison.")
                        break
        except Exception as exc:
            failed=True
            with self.lock:job["error"]=str(exc)[:600]
        finally:
            status="error" if failed else "complete"
            try:
                if job["review_id"]:self.store.finish_run(job["review_id"],job["id"],status)
            except Exception:
                status="error"
                with self.lock:job["error"]="Could not finish the saved review. Existing references remain in the private store."
            finally:
                with self.lock:job.update(status=status,finished_at=time.time())
                lease.__exit__(None,None,None);self.busy.release()

    def get(self,job_id):
        with self.lock:
            if job_id not in self.jobs:raise KeyError("Live comparison expired. Saved reviews remain available.")
            return copy.deepcopy(self.jobs[job_id])

    def adopt(self,job_id):
        job=self.get(job_id)
        if job["status"]=="running":raise ValueError("Wait for comparison completion before saving exploratory feedback.")
        if job["review_id"]:return self.store.get(job["review_id"])
        record=self.store.create(job["text"],"exploratory")
        self.store.start_run(record["id"],job_id,[x["model_id"] for x in job["conditions"]])
        for c in job["conditions"]:
            if c["phase"] in {"complete","error"}:self.store.add_prediction(record["id"],job_id,c["model_id"],c.get("result"),c.get("error"))
        self.store.finish_run(record["id"],job_id,job["status"])
        with self.lock:self.jobs[job_id]["review_id"]=record["id"]
        return self.store.get(record["id"])


def history():
    items=[]
    for milestone in ["m23","m24"]:
        path=ROOT/f"evidence/{milestone}-results.json"
        if not path.exists():continue
        d=json.loads(path.read_text());conditions=d["conditions"]
        items.append({"milestone":milestone.upper(),"supported_n":conditions["C"]["supported_n"],
            "supported_accuracy":conditions["C"]["supported_accuracy"],"clarification_n":conditions["C"]["clarification_n"],
            "clarification_accuracy":conditions["C"]["clarification_success_rate"],"prior_supported":conditions["B"]["supported_accuracy"],
            "prior_label":"M22 common contract" if milestone=="m23" else "M23 on fresh M24 cohort",
            "promotion":False,"limitation":"Different frozen cohorts; not owner human reviews. M24 clarification is entirely constructed." if milestone=="m24" else "Natural supported cases; natural/constructed negatives; no independent human annotation."})
    return items


class Handler(LabHandler):
    def local(self):
        host=self.headers.get("Host");allowed={f"localhost:{self.server.server_port}",f"127.0.0.1:{self.server.server_port}"}
        if host not in allowed:raise ValueError("Open this application through its localhost URL.")
        origin=self.headers.get("Origin")
        if origin and origin!="http://"+host:raise ValueError("Same-origin local requests required.")

    def body(self,limit=32768):
        self.local();lengths=self.headers.get_all("Content-Length",[])
        if self.headers.get("Transfer-Encoding") or len(lengths)!=1 or not lengths[0].isdigit():raise ValueError("One Content-Length is required.")
        n=int(lengths[0])
        if n>limit:raise ValueError("Request too large. Use smaller import files or the local --import-reviews command.")
        if self.headers.get("Content-Type","").split(";")[0]!="application/json":raise ValueError("application/json required.")
        raw=self.rfile.read(n)
        if len(raw)!=n:raise ValueError("Incomplete request body.")
        from .intent_slots import _unique_object,_reject_constant
        return json.loads(raw.decode(),object_pairs_hook=_unique_object,parse_constant=_reject_constant)

    def do_GET(self):
        try:
            self.local();url=urlsplit(self.path);path=url.path;query=parse_qs(url.query)
            assets={"/":("index.html","text/html"),"/lab.css":("lab.css","text/css"),"/lab.js":("lab.js","text/javascript")}
            if path in assets:
                name,media=assets[path];self.send_body(200,files("project01").joinpath("function_lab",name).read_bytes(),media+"; charset=utf-8");return
            if path=="/health":self.reply(200,{"status":"ready","busy":self.server.jobs.busy.locked(),"training":False});return
            if path=="/api/config":
                self.reply(200,{"models":VARIANTS,"base_model":MODEL_ID,"revision":REVISION,"generation":native.GEN,
                    "operations":OPERATIONS,"judgments":JUDGMENTS,"verification_mode":self.server.store.actor_kind=="agent_verification",
                    "examples":[{"id":x.get("id",str(i)),"text":x["text"]} for i,x in enumerate(json.loads((ROOT/"configs/m24-demo-cases.json").read_text())["examples"])],
                    "storage":"Private SQLite; no access-log prompts. Explicit reviews persist; unsaved live results expire.","history":history()});return
            if path=="/api/queue":self.reply(200,{"items":[{k:v for k,v in x.items() if k in {"id","text","kind","family_id","prior_exposure","source_id"}} for x in self.server.store.queue.values()]});return
            if path=="/api/reviews":
                self.reply(200,{"records":[{k:r[k] for k in ["id","text","queue_id","annotation_mode","actor_kind","origin","updated_at"]}|
                    {"references":len(r["references"]),"predictions":len(r["predictions"])} for r in self.server.store.all()]});return
            if path=="/api/summary":self.reply(200,self.server.store.summary(query.get("actor",["human"])[0],query.get("bucket",["prospective"])[0]));return
            match=re.fullmatch(r"/api/(reviews|jobs)/([a-f0-9]{32})",path)
            if match:
                self.reply(200,self.server.store.get(match[2]) if match[1]=="reviews" else self.server.jobs.get(match[2]));return
            match=re.fullmatch(r"/api/exports/(reviews-[a-f0-9]{32}\.jsonl)",path)
            if match:
                file=self.server.store.directory/"exports"/match[1]
                if not file.is_file():raise KeyError("Export not found.")
                self.send_body(200,file.read_bytes(),"application/x-ndjson; charset=utf-8");return
            self.reply(404,{"error":"Not found."})
        except KeyError as exc:self.reply(404,{"error":str(exc)})
        except (ValueError,TypeError,UnicodeError) as exc:self.reply(400,{"error":str(exc)[:600]})

    def do_POST(self):
        try:
            path=urlsplit(self.path).path;body=self.body(16*1024*1024 if path=="/api/import" else 32768)
            if not isinstance(body,dict):raise ValueError("Expected a JSON object.")
            store=self.server.store
            if path=="/api/compare":self.reply(202,{"id":self.server.jobs.submit(body)});return
            if path=="/api/reviews":self.reply(201,store.create(body.get("text"),body.get("mode"),body.get("queue_id")));return
            if path=="/api/reviews/from-job":self.reply(201,self.server.jobs.adopt(body.get("job_id")));return
            match=re.fullmatch(r"/api/reviews/([a-f0-9]{32})/(reference|judgment|correction)",path)
            if match:
                self.reply(200,getattr(store,match[2])(match[1],body));return
            if path=="/api/export":
                exported=store.export();self.reply(201,{**exported,"url":"/api/exports/"+exported["filename"],"private_location":"exports/"+exported["filename"]});return
            if path=="/api/import":self.reply(200,store.import_text(body.get("content","")));return
            self.reply(404,{"error":"Not found."})
        except BlockingIOError as exc:self.reply(409,{"error":str(exc)})
        except KeyError as exc:self.reply(404,{"error":str(exc)})
        except (ValueError,TypeError,UnicodeError,TimeoutError,RecursionError) as exc:self.reply(400,{"error":str(exc)[:600]})


class Server(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,store,runner=run_isolated):
        self.store=store;self.jobs=Comparisons(store,runner)
        super().__init__(address,Handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--port",type=int,default=8770)
    parser.add_argument("--data-dir",type=Path,default=APP_ROOT/"private")
    parser.add_argument("--verification",action="store_true",help="Mark all annotations agent verification, never owner evidence")
    parser.add_argument("--import-reviews",type=Path);parser.add_argument("--worker",choices=VARIANTS,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.worker:return worker(args.worker)
    os.umask(0o077);directory=args.data_dir.resolve()
    if not directory.is_relative_to(APP_ROOT.resolve()):parser.error("Private storage must stay under runs/functiongemma-lab/.")
    if not 0<args.port<65536:parser.error("Choose a port from 1 to 65535.")
    queue_path=APP_ROOT/"review-queue.json";queue=json.loads(queue_path.read_text())["items"] if queue_path.exists() else []
    public_demos=json.loads((ROOT/"configs/m24-demo-cases.json").read_text())["examples"]
    # Public demonstrations are already exposed; no gold answers are sent to a worker.
    known=[{"id":"known-demo-"+str(i),"text":x["text"],"kind":"historical_demo","prior_exposure":True} for i,x in enumerate(public_demos)]
    try:
        with exclusive(directory/"server.lock"):
            store=ReviewStore(directory,"agent_verification" if args.verification else "human",queue+known)
            # Known demonstrations are exposure metadata, not duplicated queue entries.
            store.queue={x["id"]:x for x in queue}
            if args.import_reviews:
                print(json.dumps(store.import_text(args.import_reviews.read_text())));return 0
            store.recover_interrupted()
            with Server(("127.0.0.1",args.port),store) as server:
                def stop(*_):raise KeyboardInterrupt
                signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
                print(f"FunctionGemma Lab: http://127.0.0.1:{server.server_port}",flush=True)
                print("Agent verification store; not owner evidence." if args.verification else "Owner review store ready; no model is promoted or executed as an action.",flush=True)
                try:server.serve_forever()
                except KeyboardInterrupt:pass
                finally:
                    server.jobs.closed=True
                    with ACTIVE_LOCK:
                        for pid in list(ACTIVE):
                            try:os.killpg(pid,signal.SIGTERM)
                            except ProcessLookupError:pass
    except OSError as exc:
        print(f"Could not start the local Lab ({exc.strerror or str(exc)}). The port or private store may already be in use. Use the existing app or choose --port 8771.",file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":raise SystemExit(main())

"""Private, versioned review history. Nothing in this module trains a model."""
from __future__ import annotations
import copy
import hashlib
import json
import os
import re
from pathlib import Path
import sqlite3
import time
import uuid
from .functiongemma_runtime import JUDGMENTS, VARIANTS, check_interpretation, inspect_prediction, strict_match, native

SCHEMA = "project01.functiongemma.review.v1"


def text_key(text):
    return hashlib.sha256(" ".join(text.casefold().split()).encode()).hexdigest()


def clean_text(value, limit=4096, required=False):
    if not isinstance(value, str) or len(value.encode()) > limit or (required and not value.strip()):
        raise ValueError(f"Enter {'nonempty ' if required else ''}text within {limit} UTF-8 bytes.")
    return value


class ReviewStore:
    def __init__(self, directory, actor_kind="human", queue=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.directory, 0o700)
        self.path = self.directory / "reviews.sqlite3"
        self.actor_kind = actor_kind
        self.queue = {q["id"]: q for q in queue or []}
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS reviews(id TEXT PRIMARY KEY,body TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS exposures(key TEXT PRIMARY KEY,at REAL NOT NULL,source TEXT NOT NULL);
            """)
            old = db.execute("SELECT value FROM metadata WHERE key='schema'").fetchone()
            if old and old[0] != SCHEMA:
                raise ValueError("Unsupported private review database version.")
            db.execute("INSERT OR IGNORE INTO metadata VALUES('schema',?)", (SCHEMA,))
            for q in self.queue.values():
                if q.get("prior_exposure"):
                    db.execute("INSERT OR IGNORE INTO exposures VALUES(?,?,?)", (text_key(q["text"]), 0., "historical_queue"))
        os.chmod(self.path, 0o600)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.execute("PRAGMA busy_timeout=10000")
        return db

    def get(self, record_id):
        if not isinstance(record_id,str) or not re.fullmatch(r"[a-f0-9]{32}",record_id):raise ValueError("Invalid review ID.")
        with self.connect() as db:
            row = db.execute("SELECT body FROM reviews WHERE id=?", (record_id,)).fetchone()
        if not row:
            raise KeyError("Review not found.")
        return json.loads(row[0])

    def all(self):
        with self.connect() as db:
            return [json.loads(x[0]) for x in db.execute("SELECT body FROM reviews ORDER BY rowid DESC")]

    def edit(self, record_id, function):
        if not isinstance(record_id,str) or not re.fullmatch(r"[a-f0-9]{32}",record_id):raise ValueError("Invalid review ID.")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT body FROM reviews WHERE id=?", (record_id,)).fetchone()
            if not row:
                raise KeyError("Review not found.")
            record = json.loads(row[0])
            function(record, db)
            record["updated_at"] = time.time()
            db.execute("UPDATE reviews SET body=? WHERE id=?", (json.dumps(record, allow_nan=False), record_id))
        return record

    def create(self, text, mode, queue_id=None):
        clean_text(text, required=True)
        if mode not in {"blind", "exploratory"}:
            raise ValueError("Choose blind or exploratory review.")
        q = self.queue.get(queue_id) if queue_id else None
        if queue_id and (not q or q["text"] != text):
            raise ValueError("Queue item changed; add the edited command as a new example.")
        origin = ({k:q.get(k) for k in ["kind", "family_id", "prior_exposure", "source_id"]} if q else
                  {"kind":"user_authored", "family_id":None, "prior_exposure":False})
        with self.connect() as db:
            prior = db.execute("SELECT source FROM exposures WHERE key=?", (text_key(text),)).fetchone()
            origin["prior_exposure"] = bool(origin.get("prior_exposure") or prior)
            now = time.time()
            record = {"schema":SCHEMA, "id":uuid.uuid4().hex, "text":text, "queue_id":queue_id,
                "origin":origin, "annotation_mode":mode, "actor_kind":self.actor_kind,
                "created_at":now, "updated_at":now, "imported_unverified":False,
                "references":[], "runs":[], "predictions":[], "judgments":[], "corrections":[]}
            db.execute("INSERT INTO reviews VALUES(?,?)", (record["id"],json.dumps(record)))
        return record

    def reference(self, record_id, body):
        def apply(record, db):
            if not isinstance(body, dict) or set(body)-{"primary","alternatives","ambiguous","status","confidence","notes","reviewer","prior_exposure"}:
                raise ValueError("Unexpected reference fields.")
            status, confidence = body.get("status"), body.get("confidence")
            if status not in {"resolved","unresolved"} or confidence not in {"high","medium","low","disputed"}:
                raise ValueError("Choose reference status and confidence.")
            primary = body.get("primary")
            if primary is None and status != "unresolved":
                raise ValueError("Choose an intended function, or mark the reference unresolved.")
            if primary is not None:
                check_interpretation(primary, record["text"])
            alternatives = body.get("alternatives", [])
            if not isinstance(alternatives,list) or len(alternatives)>32:
                raise ValueError("Alternatives must be a list of at most 32 interpretations.")
            for alternative in alternatives:
                check_interpretation(alternative,record["text"])
            exposed = db.execute("SELECT source FROM exposures WHERE key=?", (text_key(record["text"]),)).fetchone()
            attempted = bool(record["runs"] or record["predictions"])
            known = bool(record["origin"].get("prior_exposure") or body.get("prior_exposure") or exposed)
            after = attempted or (exposed and exposed[0] != "historical_queue") or record["annotation_mode"] == "exploratory"
            entry = {"revision":len(record["references"])+1, "recorded_at":time.time(),
                "primary":primary, "alternatives":alternatives, "ambiguous":bool(body.get("ambiguous")),
                "status":status, "confidence":confidence, "notes":clean_text(body.get("notes","")),
                "reviewer":clean_text(body.get("reviewer",""),200), "actor_kind":self.actor_kind,
                "basis":"post_prediction" if after else "before_predictions", "prior_exposure_known":known}
            record["references"].append(entry)
        return self.edit(record_id,apply)

    def start_run(self, record_id, job_id, models):
        def apply(record, _db):
            if record["annotation_mode"] == "blind" and not record["references"]:
                raise ValueError("Save a reference or mark it unresolved before revealing predictions.")
            if any(x["status"]=="running" for x in record["runs"]):
                raise ValueError("This review already has a running comparison.")
            revision = record["references"][-1]["revision"] if record["references"] else None
            record["runs"].append({"id":job_id,"started_at":time.time(),"models":models,"status":"running","reference_revision":revision})
        return self.edit(record_id,apply)

    def add_prediction(self, record_id, job_id, model_id, result=None, error=None):
        def apply(record, db):
            run = next(x for x in record["runs"] if x["id"]==job_id)
            record["predictions"].append({"id":uuid.uuid4().hex,"run_id":job_id,"model_id":model_id,
                "reference_revision":run["reference_revision"],"received_at":time.time(),"result":result,"error":error})
            if result:
                db.execute("INSERT OR IGNORE INTO exposures VALUES(?,?,?)",(text_key(record["text"]),time.time(),"local_inference"))
        return self.edit(record_id,apply)

    def finish_run(self, record_id, job_id, status):
        def apply(record, _db):
            run=next(x for x in record["runs"] if x["id"]==job_id)
            run.update(status=status,finished_at=time.time())
        return self.edit(record_id,apply)

    def recover_interrupted(self):
        for record in self.all():
            if any(x["status"]=="running" for x in record["runs"]):
                def apply(row,_db):
                    for run in row["runs"]:
                        if run["status"]=="running":run.update(status="interrupted",finished_at=time.time())
                self.edit(record["id"],apply)

    def mark_exposed(self,text):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO exposures VALUES(?,?,?)",(text_key(text),time.time(),"local_inference"))

    def judgment(self, record_id, body):
        def apply(record,_db):
            if body.get("category") not in JUDGMENTS:
                raise ValueError("Choose an assessment; no answer is selected automatically.")
            if not any(x["id"]==body.get("prediction_id") for x in record["predictions"]):
                raise ValueError("Choose a saved prediction.")
            if not any(x["revision"]==body.get("reference_revision") for x in record["references"]):
                raise ValueError("Save and select the reference revision you are assessing against.")
            record["judgments"].append({"id":uuid.uuid4().hex,"recorded_at":time.time(),"actor_kind":self.actor_kind,
                "prediction_id":body["prediction_id"],"reference_revision":body["reference_revision"],
                "category":body["category"],"notes":clean_text(body.get("notes",""))})
        return self.edit(record_id,apply)

    def correction(self,record_id,body):
        def apply(record,_db):
            if not any(x["id"]==body.get("prediction_id") for x in record["predictions"]):
                raise ValueError("Choose the original saved prediction.")
            errors=check_interpretation(body.get("interpretation"),record["text"],additions=True)
            record["corrections"].append({"id":uuid.uuid4().hex,"recorded_at":time.time(),"actor_kind":self.actor_kind,
                "prediction_id":body["prediction_id"],"interpretation":body["interpretation"],
                "source_grounding_errors":errors,"supplies_new_information":bool(errors),
                "notes":clean_text(body.get("notes","")),"basis":"post_prediction_user_edit"})
        return self.edit(record_id,apply)

    @staticmethod
    def bucket(record, reference):
        if record.get("imported_unverified"):return "imported"
        if record["annotation_mode"]=="exploratory" or reference["basis"]=="post_prediction":return "exploratory"
        return "prior_exposure" if reference.get("prior_exposure_known") else "prospective"

    def summary(self,actor="human",bucket="prospective"):
        if actor not in {"human","agent_verification"} or bucket not in {"prospective","exploratory","prior_exposure","imported"}:
            raise ValueError("Unknown summary group.")
        records=[r for r in self.all() if r["actor_kind"]==actor]
        totals={"records":len(records),"references":sum(bool(r["references"]) for r in records),
            "judgments":sum(len(r["judgments"]) for r in records),"unresolved_references":sum(bool(r["references"] and (r["references"][-1]["status"]=="unresolved" or r["references"][-1]["confidence"]=="disputed")) for r in records)}
        result={key:{"strict_correct":0,"strict_n":0,"semantic_correct":0,"semantic_n":0,"function_correct":0,
            "task_errors":0,"when_errors":0,"clarification_correct":0,"clarification_n":0,"unnecessary_clarification":0,
            "unsupported_correct":0,"unsupported_n":0,"inappropriate_activation":0,"unresolved":0,"uncertain":0,"failed_attempts":0} for key in VARIANTS}
        groups={key:0 for key in ["prospective","exploratory","prior_exposure","imported"]}
        for record in records:
            for group in {self.bucket(record,ref) for ref in record["references"]}:groups[group]+=1
            for model in VARIANTS:
                predictions=[p for p in record["predictions"] if p["model_id"]==model]
                if not predictions:continue
                p=predictions[0]  # First attempt per model/record; no retry cherry-picking.
                refs={x["revision"]:x for x in record["references"]}
                ref=refs.get(p["reference_revision"])
                if bucket=="exploratory":
                    candidates=[x for x in record["references"] if self.bucket(record,x)=="exploratory"]
                    if candidates:ref=candidates[-1]
                if not ref or self.bucket(record,ref)!=bucket:continue
                counter=result[model]
                if ref["status"]!="resolved" or ref["confidence"]=="disputed" or not ref["primary"]:
                    counter["unresolved"]+=1;continue
                prediction=p["result"] or {"raw":"","finish":"error"}
                call,errors=inspect_prediction(prediction,record["text"])
                primary=ref["primary"];op=call["operation"] if call else None;args=call["arguments"] if call else {}
                counter["strict_n"]+=1;counter["strict_correct"]+=strict_match(record["text"],primary,prediction)
                counter["function_correct"]+=op==primary["operation"];counter["failed_attempts"]+=bool(p["error"])
                if primary["operation"] in native.POS:
                    for field,name in [("task","task_errors"),("when","when_errors")]:
                        counter[name]+=args.get(field)!=primary["arguments"].get(field)
                    counter["unnecessary_clarification"]+=op=="request_clarification"
                if primary["operation"]=="request_clarification":
                    counter["clarification_n"]+=1;counter["clarification_correct"]+=strict_match(record["text"],primary,prediction)
                if primary["operation"]=="unsupported_request":
                    counter["unsupported_n"]+=1;counter["unsupported_correct"]+=strict_match(record["text"],primary,prediction)
                    counter["inappropriate_activation"]+=any("<start_function_call>call:"+x+"{" in prediction.get("raw","") for x in native.POS)
                judgments=[j for j in record["judgments"] if j["prediction_id"]==p["id"] and j["reference_revision"]==ref["revision"] and j["actor_kind"]==actor]
                if judgments:
                    judgment=judgments[-1]
                    if judgment["category"]=="uncertain":counter["uncertain"]+=1
                    else:
                        counter["semantic_n"]+=1;counter["semantic_correct"]+=judgment["category"] in {"fully_correct","equivalent"}
        return {"actor":actor,"bucket":bucket,"totals":totals,"groups":groups,"models":result,
            "policy":"First attempt per model/record. Strict uses the sealed primary reference; semantic requires an explicit assessment against that revision. Alternatives are shown, not automatically human-credited. Unresolved/disputed references and uncertain semantic assessments are separately counted. No untouched benchmark claim."}

    def export(self):
        directory=self.directory/"exports";directory.mkdir(exist_ok=True,mode=0o700)
        name="reviews-"+uuid.uuid4().hex+".jsonl";path=directory/name;pending=path.with_suffix(".pending")
        records=self.all()
        with pending.open("x") as stream:
            os.chmod(pending,0o600)
            stream.write(json.dumps({"schema":SCHEMA,"kind":"header","exported_at":time.time(),"records":len(records)})+"\n")
            for record in records:stream.write(json.dumps({"kind":"review","record":record},allow_nan=False)+"\n")
            stream.flush();os.fsync(stream.fileno())
        pending.rename(path)
        return {"filename":name,"records":len(records),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}

    def import_text(self,text):
        if not isinstance(text,str):raise ValueError("Expected JSONL text.")
        from .intent_slots import _unique_object,_reject_constant
        lines=[json.loads(x,object_pairs_hook=_unique_object,parse_constant=_reject_constant) for x in text.splitlines() if x.strip()]
        if any(not isinstance(x,dict) for x in lines):raise ValueError("Expected JSON objects in the export.")
        if not lines or lines[0].get("schema")!=SCHEMA or lines[0].get("kind")!="header":
            raise ValueError("Expected a version-1 FunctionGemma review JSONL export.")
        if lines[0].get("records")!=len(lines)-1:raise ValueError("Export record count mismatch.")
        records=[]
        for line in lines[1:]:
            record=copy.deepcopy(line.get("record"));self.validate_import(record)
            if line.get("kind")!="review":raise ValueError("Unexpected export entry.")
            records.append(record)
        if len({r["id"] for r in records})!=len(records):raise ValueError("Duplicate review IDs in export.")
        added=existing=0
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for record in records:
                old=db.execute("SELECT body FROM reviews WHERE id=?",(record["id"],)).fetchone()
                if old:
                    current=json.loads(old[0]);incoming=copy.deepcopy(record)
                    for value in [current,incoming]:
                        value.pop("imported_at",None);value.pop("imported_unverified",None)
                    if current!=incoming:raise ValueError("Conflicting existing review ID; no records were overwritten.")
                    existing+=1;continue
                record["imported_unverified"]=True;record["imported_at"]=time.time()
                db.execute("INSERT INTO reviews VALUES(?,?)",(record["id"],json.dumps(record,allow_nan=False)))
                db.execute("INSERT OR IGNORE INTO exposures VALUES(?,?,?)",(text_key(record["text"]),time.time(),"imported_record"))
                added+=1
        return {"added":added,"already_present":existing,"provenance":"Imported history preserved; new imports are unverified and excluded from prospective owner metrics."}

    @staticmethod
    def validate_import(record):
        if not isinstance(record,dict) or record.get("schema")!=SCHEMA or not isinstance(record.get("id"),str) or not re.fullmatch(r"[a-f0-9]{32}",record["id"]):
            raise ValueError("Invalid review record/version.")
        clean_text(record.get("text"),required=True)
        if record.get("annotation_mode") not in {"blind","exploratory"} or record.get("actor_kind") not in {"human","agent_verification"}:
            raise ValueError("Invalid annotation provenance.")
        for field in ["references","predictions","runs","judgments","corrections"]:
            if not isinstance(record.get(field),list):raise ValueError("Incomplete review history.")
        if not isinstance(record.get("origin"),dict) or any(k not in record for k in ["queue_id","created_at","updated_at"]):
            raise ValueError("Missing review provenance.")
        revisions=set()
        for i,ref in enumerate(record["references"],1):
            if not isinstance(ref,dict) or ref.get("revision")!=i or ref.get("status") not in {"resolved","unresolved"} or ref.get("confidence") not in {"high","medium","low","disputed"} or ref.get("basis") not in {"before_predictions","post_prediction"}:
                raise ValueError("Invalid reference history.")
            if not isinstance(ref.get("recorded_at"),(int,float)) or ref.get("actor_kind") not in {"human","agent_verification"}:raise ValueError("Invalid reference provenance.")
            if ref.get("primary") is not None:check_interpretation(ref["primary"],record["text"])
            elif ref["status"]=="resolved":raise ValueError("Resolved reference missing primary.")
            if not isinstance(ref.get("alternatives"),list):raise ValueError("Missing alternatives.")
            for alt in ref["alternatives"]:check_interpretation(alt,record["text"])
            revisions.add(i)
        run_ids=set()
        for run in record["runs"]:
            if not isinstance(run,dict) or not isinstance(run.get("id"),str) or run["id"] in run_ids or run.get("status") not in {"running","complete","error","interrupted"} or not isinstance(run.get("models"),list) or any(x not in VARIANTS for x in run["models"]):raise ValueError("Invalid run history.")
            if run.get("reference_revision") is not None and run["reference_revision"] not in revisions:raise ValueError("Unknown run reference.")
            run_ids.add(run["id"])
        prediction_ids=set()
        for p in record["predictions"]:
            if not isinstance(p,dict) or not isinstance(p.get("id"),str) or p["id"] in prediction_ids or p.get("model_id") not in VARIANTS or p.get("run_id") not in run_ids or not {"result","error","reference_revision"}<=p.keys():raise ValueError("Invalid prediction history.")
            if p["reference_revision"] is not None and p["reference_revision"] not in revisions:raise ValueError("Unknown prediction reference.")
            if p["result"] is not None:
                result=p["result"]
                if not isinstance(result,dict) or not isinstance(result.get("raw"),str) or not isinstance(result.get("finish"),str):raise ValueError("Invalid native prediction.")
            prediction_ids.add(p["id"])
        for j in record["judgments"]:
            if not isinstance(j,dict) or j.get("category") not in JUDGMENTS or j.get("prediction_id") not in prediction_ids or j.get("reference_revision") not in revisions or j.get("actor_kind") not in {"human","agent_verification"}:raise ValueError("Invalid assessment history.")
        for c in record["corrections"]:
            if not isinstance(c,dict) or c.get("prediction_id") not in prediction_ids:raise ValueError("Invalid correction history.")
        json.dumps(record,allow_nan=False)

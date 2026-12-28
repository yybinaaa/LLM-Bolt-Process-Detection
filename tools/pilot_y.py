"""Y paired inference. X inputs and all prior caches remain read-only."""
import argparse
import csv
import hashlib
import io
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from tools import pilot_x as x
from boltcheck.stages.cases import zones
from boltcheck.stages.y_match import fit
from boltcheck.stages.runner import save,digest
from tools.tuv_fit import immutable_json,read_json

CFG=read_json(ROOT/"configs/y-v1.json")
OLD=Path(os.environ.get("X_RUN",ROOT.parent/"LLM-Bolt-Process-Detection-X/runs/three_stage/x-v1"))
OUT=ROOT/"runs/three_stage/y-v1"
GROUPS=("Y0","Y1","Y2","Y3","Y4")
RULES=("ring","row","col")
LETTERS="ABC"
check=x.check


def prompt(text,order):
    choices="\n".join(letter+" "+CFG["definitions"][rule] for letter,rule in zip(LETTERS,order))
    return f"钢板为8行8列。规则描述：{text}\n请选择与描述对应的分区定义。\n{choices}\n只回答一个大写字母 A、B 或 C。"


def choice(out,order):
    if out["finish_reason"]!="stop":
        return "invalid","none","stop_error"
    letter=out["text"].strip()
    if letter not in tuple(LETTERS):
        return "invalid","none","invalid"
    return order[LETTERS.index(letter)],letter,"ok"


def old_csv(path):
    rows=list(csv.DictReader(path.open(encoding="utf-8")))
    for r in rows:
        for k,v in r.items():
            if v in ("True","False"):
                r[k]=v=="True"
            elif not v:
                r[k]=None
            elif k in ("obs_x","obs_y"):
                r[k]=float(v)
            elif k in ("noise","cell_hits","expected_i","expected_j","expected_r","expected_c","i","j","r","c"):
                r[k]=int(v)
    return rows


def setup(size):
    from huggingface_hub import snapshot_download
    release=OLD/"verified"/size
    check(x.file_sha(release/"report.json")==CFG["report_sha256"][size],"X release")
    report=read_json(release/"report.json")
    check(x.file_sha(OLD/"inputs.json")==report["audit"]["inputs_sha256"]==CFG["inputs_sha256"],"X data")
    data=read_json(OLD/"inputs.json")
    boards,rules=data["boards"],data["rules"]
    check(len(boards)==24 and len(rules)==12 and len({q["id"] for b in boards for q in b["tasks"]})==48,"tasks")
    archived={}
    for name,expected in report["csv_sha256"].items():
        check(x.file_sha(release/name)==expected,"X scores")
        rows=old_csv(release/name)
        for g in x.GROUPS:
            sub=[r for r in rows if r["group"]==g]
            check(x.aggregate(sub)==report["results"][name[:-4]][g],"X summary")
            archived[name[:-4],g]=sub
    fields=("size","group","step","snapshot","weights","tokenizer","base_weights","thinking","sample","precision","audit_sha256")
    meta={k:report["manifest"][k] for k in fields}
    check(read_json(OLD/size/"manifest.json")==meta and x.file_sha(OLD/"audit.json")==meta["audit_sha256"],"manifest")
    group,step,sha,rev=x.CFG["models"][size]
    snap=Path(snapshot_download(x.MODELS[size],local_files_only=True))
    check(x.CFG==report["audit"]["config"] and x.LIMITS==x.CFG["limits"]
          and [x.PROMPT_VERSION,x.VERSION]==x.CFG["versions"],"protocol mismatch")
    check((size,group,step,rev,False,False,"nf4-bf16-double")==
          tuple(meta[k] for k in ("size","group","step","snapshot","thinking","sample","precision")),"settings")
    check(snap.name==rev and all(x.file_sha(snap/k)==v for d in ("base_weights","tokenizer")
                                  for k,v in meta[d].items()),"base files")
    selected=read_json(x.TUV/"selection"/size/(group+".json"))
    ck=x.TUV/"fit"/size/group/selected["adapter"]
    check(selected["selected_step"]==x.verify_checkpoint(ck)["global_step"]==step
          and x.adapter_hashes(ck)==selected["adapter_sha256"]==meta["weights"]
          and meta["weights"]["adapter_model.safetensors"]==sha,"adapter")
    check(len(list((OLD/size/"cache/judge").glob("*.json")))==report["calls"]["judge"],"X cache inventory")
    for zone,z in rules.items():
        check(zones(x.BOARD,zone.split("-")[1])==z["table"],"rules")
    immutable_json(OUT/size/"manifest.json",dict(config=CFG,model=meta))
    return boards,rules,meta,snap,ck,archived,report


def matches(boards,create=False):
    dest=OUT/"geometry.json"
    if not dest.exists():
        check(create,"run check first")
        records={}
        start=time.monotonic()
        for b in boards:
            for n in x.LEVELS:
                coords=b["xy"][str(n)]
                cells,info=fit(coords)
                axis,state=x.geometry(coords)
                records[f'{b["id"]}-{n}']=dict(signature=digest(coords),cells=cells,fit=info,axis=axis,state=state)
        immutable_json(dest,dict(records=records,seconds=time.monotonic()-start))
    cache=read_json(dest)
    check(len(cache["records"])==72,"fit count")
    for b in boards:
        for n in x.LEVELS:
            row=cache["records"][f'{b["id"]}-{n}']
            check(row["signature"]==digest(b["xy"][str(n)]),"coordinate hash")
            for field in ("axis","cells"):
                if row[field] is not None:
                    row[field]=list(map(tuple,row[field]))
                    check(sorted(row[field])==x.BOARD.all_rc(),"bijection")
            if n==0:
                check(row["cells"]==row["axis"]==x.by_step(b["grid"]),"clean round trip")
    return cache


class Runtime(x.Runtime):
    def __init__(self,meta,snap,ck,readonly):
        super().__init__(meta,snap,ck,readonly)
        self.root=OUT/meta["size"]/"cache"
        self.old=OLD/meta["size"]/"cache/judge"
        self.reused=set()

    def ask(self,task,text):
        if task=="judge":
            key=x.cache_key(self.manifest,task,text)
            old=self.old/(key+".json")
            if old.is_file() and key not in self.seen:
                rec=read_json(old)
                check(rec["key"]==key and digest([key,rec["output"]])==rec["sha256"],"X cache digest")
                check(not (self.root/task/old.name).exists(),"duplicate generation")
                self.seen[key]=rec["output"]
                self.reused.add(key)
                return rec["output"]
        return super().ask(task,text)

    def choose(self,text):
        key=digest([self.manifest,"choice-v1",text,CFG["choice_tokens"]])
        file=self.root/"choice"/(key+".json")
        if not file.exists():
            check(not self.readonly,"missing choice")
            if self.model is None:
                self.tok=x.load_tokenizer(self.snap,offline=True)
                self.model=x.load_model(self.snap,None,offline=True)
                self.role="base"
            check(self.role=="base","adapter leakage")
            out=x.generate(self.model,self.tok,text,CFG["choice_tokens"],x.Perf())
            save(file,x.compact(dict(key=key,output=out,sha256=digest([key,out])))+"\n",immutable=True)
            self.generated+=1
        rec=read_json(file)
        out=rec["output"]
        check(key==rec["key"] and digest([key,out])==rec["sha256"],"choice digest")
        self.calls["choice"]+=1
        self.seconds["choice"]+=out["latency_s"]
        self.tokens["choice"]+=out["completion_tokens"]
        if self.calls["choice"]%6==0:
            print("choice",self.calls["choice"],flush=True)
        return out


def choose_rules(rules,ask):
    records={}
    chosen={}
    prompts=set()
    confusion={k:dict.fromkeys((*RULES,"invalid"),0) for k in RULES}
    for zone,z in sorted(rules.items()):
        target=zone.split("-")[1]
        answers=[]
        for n,order in enumerate(CFG["orders"]):
            text=prompt(z["text"],order)
            check(text not in prompts,"nonunique prompt")
            prompts.add(text)
            out=ask(text)
            pred,letter,state=choice(out,order)
            answers.append(dict(rotation=n,letter=letter,prediction=pred,state=state,
                                tokens=out["completion_tokens"],seconds=out["latency_s"]))
        main=answers[0]["prediction"]
        confusion[target][main]+=1
        chosen[zone]=(zones(x.BOARD,main),"ok") if main in RULES else (None,"invalid")
        records[zone]=dict(target=target,answers=answers,
                           all_correct=all(a["prediction"]==target for a in answers),
                           consistent=main in RULES and all(a["prediction"]==main for a in answers))
    check(len(prompts)==36,"choice count")
    summary=dict(confusion=confusion,records=records,consistent=sum(r["consistent"] for r in records.values()),
                 all_correct=sum(r["all_correct"] for r in records.values()),
                 accuracy=[sum(r["answers"][n]["prediction"]==r["target"] for r in records.values()) for n in range(3)],
                 invalid=[sum(r["answers"][n]["state"]!="ok" for r in records.values()) for n in range(3)])
    return chosen,summary

def breakdown(sub,prior):
    out={k:dict(correct=[],wrong=[],unresolved=[],false_compliant=[],wrong_rc=[],false_alarm=[])
         for k in ("blocked","available")}
    for bid in sorted({r["board"] for r in sub}):
        rows=[r for r in sub if r["board"]==bid]
        check(len(rows)==2,"lost partner")
        item=out["blocked" if prior[bid] else "available"]
        category=("unresolved" if any(r["status"]!="ok" for r in rows)
                  else "correct" if all(r["strict"] for r in rows) else "wrong")
        item[category].append(bid)
        for r in rows:
            if r["missed"]:
                item["false_compliant"].append(bid)
            if r["false_alarm"]:
                item["false_alarm"].append(bid)
            if r["i"] and r["expected_i"] and (r["r"],r["c"])!=(r["expected_r"],r["expected_c"]):
                item["wrong_rc"].append(bid)
    return out


def publish(path,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    save(path,buf.getvalue(),immutable=True)


def run(size,setup_data,geom,readonly):
    boards,rules,meta,snap,ck,archived,xreport=setup_data
    dest=OUT/size/"public"
    rt=Runtime(meta,snap,ck,readonly)
    selected,diagnostic=choose_rules(rules,rt.choose)
    rt.unload()
    details,unique,fitinfo=[],{},[]
    counters=Counter()
    for b in boards:
        original=x.by_step(b["grid"])
        shared={}
        for n in x.LEVELS:
            rec=geom["records"][f'{b["id"]}-{n}']
            exact=(original,"ok")
            axis=(rec["axis"],rec["state"])
            matching=(rec["cells"],"ok")
            wrong=[idx for idx,(r,s) in enumerate(zip(original,rec["cells"]),1) if r!=s]
            info=rec["fit"]
            fitinfo.append(dict(board=b["id"],noise=n,axis_state=rec["state"],
                x0=info["x0"],y0=info["y0"],dx=info["dx"],dy=info["dy"],cost=info["cost"],
                ambiguous=" ".join(map(str,info["ambiguous_steps"])),cell_hits=64-len(wrong),
                wrong_steps=" ".join(map(str,wrong)),
                assigned_rc=" ".join(str(r)+str(c) for r,c in rec["cells"])))
            for q in b["tasks"]:
                task=q["id"]
                table=rules[q["zone"]]["table"]
                gold=(table,"ok")
                predicted=selected[q["zone"]]
                paths=[(axis,gold),(matching,gold),(exact,predicted),(axis,predicted),(matching,predicted)]
                for g,((cells,state),(grid,zone_state)) in zip(GROUPS,paths,strict=True):
                    if g=="Y0" and cells is not None:
                        key=x.cache_key(meta,"judge",x.main_prompt(x.ranks(cells,grid)))
                        check((rt.old/(key+".json")).is_file(),"missing X1 cache")
                    if g=="Y2" and n:
                        seq,preds=shared[task]
                    else:
                        seq,preds=x.predict(cells,grid,rt.ask)
                        if g=="Y2":
                            shared[task]=(seq,preds)
                    code=hashlib.sha256(bytes(seq)).hexdigest() if seq else ""
                    if g=="Y0":
                        expected=xreport["sequence_audit"]["by_task"][task][str(n)]["X1"]
                        check(code==expected,"Y0 X1 input mismatch")
                        if seq:
                            check(x.cache_key(meta,"judge",x.main_prompt(seq)) in rt.reused,"Y0 cache")
                    if not seq:
                        counters["blocked"]+=1
                    else:
                        p,m=preds["program"],preds["model"]
                        check(unique.setdefault(code,(p,m))==(p,m),"identical input mismatch")
                        label="truth" if seq==x.ranks(original,table) else "changed"
                        counters[label+"_rows"]+=1
                        counters[label+"_exact"]+=p==m
                    for engine,pred in preds.items():
                        row=x.score(b,q,n,g,cells,grid,table,state,zone_state,seq,engine,pred)
                        row["seq_id"]=code
                        details.append(row)
    rt.unload()
    check(len(details)==1440 and len(unique)==rt.calls["judge"]+len(rt.reused),"counts")
    check(len(unique)+rt.hits["judge"]==sum(r["engine"]=="model" and not r["blocked"] and
          (r["group"]!="Y2" or r["noise"]==0) for r in details),"cache accounting")
    report=dict(config=CFG,manifest=meta,choice=diagnostic,results={},paired={},stress={},
                fit_seconds=geom["seconds"],geometry_sha256=x.file_sha(OUT/"geometry.json"),
                calls=dict(rt.calls),seconds=dict(rt.seconds),tokens=dict(rt.tokens),
                x_unique_reused=len(rt.reused),judge_duplicates=rt.hits["judge"],shared_Y2_rows=96,
                input_counts=dict(counters),unique={})
    for name,flag in (("all",None),("compliant",False),("violating",True)):
        subset=[(p,m) for p,m in unique.values() if flag is None or bool(p[1])==flag]
        report["unique"][name]=dict(total=len(subset),invalid=sum(m[0]!="ok" for p,m in subset),
          verdict=sum(m[0]=="ok" and bool(m[1])==bool(p[1]) for p,m in subset),
          first=sum(m[0]=="ok" and m[1]==p[1] for p,m in subset),
          evidence=sum(m[0]=="ok" and m[2]==p[2] for p,m in subset),
          exact=sum(p==m for p,m in subset))
    codebook={h:k for k,h in enumerate(sorted(unique),1)}
    report["sequence_ids"]={str(v):k for k,v in codebook.items()}
    for row in details:
        row["seq_id"]=codebook.get(row["seq_id"])
    publish(dest/"matching.csv",fitinfo)
    for n in x.LEVELS:
        for engine in ("program","model"):
            key=f"{n}-{engine}"
            part=[r for r in details if r["noise"]==n and r["engine"]==engine]
            bygroup={g:[r for r in part if r["group"]==g] for g in GROUPS}
            for g in x.GROUPS:
                bygroup[g]=archived[key,g]
            baseline={r["task"]:r for r in bygroup["X1"]}
            for r in bygroup["Y0"]:
                check({k:v for k,v in r.items() if k!="seq_id"}==dict(baseline[r["task"]],group="Y0"),"Y0 != X1")
            report["results"][key]={g:x.aggregate(bygroup[g]) for g in GROUPS}
            report["paired"][key]={g+"-vs-"+base:x.changes(bygroup[base],bygroup[g]) for g,base in
                (("Y1","Y0"),("Y2","X0"),("Y2","X3"),("Y3","Y0"),("Y4","Y3"),("Y4","Y1"),("Y4","X4"))}
            if n==30:
                prior={r["board"]:r["blocked"] for r in bygroup["X1"]}
                check(sum(prior.values())==22 and len(prior)==24,"stress split")
                report["stress"][engine]={g:breakdown(bygroup[g],prior) for g in ("Y1","Y3","Y4")}
            publish(dest/(key+".csv"),part)
    report["csv_sha256"]={f.name:x.file_sha(f) for f in sorted(dest.glob("*.csv"))}
    save(dest/"report.json",json.dumps(report,sort_keys=True,separators=(",",":"))+"\n",immutable=True)
    print("VERIFIED",size,report["calls"],report["unique"],"fresh",rt.generated)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("check","run","audit"))
    parser.add_argument("size",choices=tuple(x.CFG["models"]))
    a=parser.parse_args()
    prepared=setup(a.size)
    cache=matches(prepared[0],a.action=="check")
    print("geometry",len(cache["records"]),"fits, hash",x.file_sha(OUT/"geometry.json"))
    if a.action!="check":
        run(a.size,prepared,cache,a.action=="audit")


if __name__=="__main__":
    main()

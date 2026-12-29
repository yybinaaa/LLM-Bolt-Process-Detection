"""AD: choose a definition without board data, then score the original two tasks."""
import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from tools import pilot_y as y
from boltcheck.inference import chat_prompt
from boltcheck.stages.runner import save, digest

x, check, read = y.x, y.check, y.read_json
OUT = ROOT/"runs/three_stage/ad-v1"
OLD = ROOT.parent/"LLM-Bolt-Process-Detection-Y/runs/three_stage/y-v1"
CFG = read(ROOT/"configs/ad-v1.json")
LOCK = ROOT/"configs/ad-manifest.json"
RULES, ABC, ORD = y.RULES, y.LETTERS, y.CFG["orders"]
METHODS = tuple("AD"+str(i) for i in range(5))
LEVELS = CFG["scoring"]["levels"]
BAD = "invalid"


def put(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False,
                          separators=(",", ":"))+"\n", immutable=True)


def pick(scores):
    if not scores or not all(math.isfinite(v) for v in scores):
        return None
    win = max(scores)
    return scores.index(win) if scores.count(win) == 1 else None


def combine(rotations):
    if len(rotations) != 3 or any(not q or len(q) != 3 for q in rotations):
        return BAD, None
    scores = [sum(q[o.index(rule)] for o,q in zip(ORD,rotations))/3 for rule in RULES]
    k = pick(scores)
    return (RULES[k] if k is not None else BAD), scores


def literal(text):
    found = [r for word,r in zip("圈行列",RULES) if word in text]
    return found[0] if len(found)==1 else BAD


def tests():
    check(ORD == [list(RULES[k:]+RULES[:k]) for k in range(3)],"rotations")
    check([literal(t) for t in ("圈圈","不按行","列","行和列","边")] ==
          ["ring","row","col",BAD,BAD],"literal")
    check(pick([1,1,0]) is None and pick([math.nan,0,1]) is None and
          pick([0,1,math.inf]) is None and combine([[0,1,2]])[0]==BAD and
          combine([[0,1,2]]*3)[0]==BAD,"block")
    for r in RULES:
        check(combine([[int(v==r) for v in o] for o in ORD])[0]==r,"mapping")
    check(y.zones(x.BOARD,"row")[0][3]==4 and y.zones(x.BOARD,"col")[0][3]==1,"orientation")
    check(y.choice(dict(text="A",finish_reason="length"),ORD[0])[0]==BAD,"stop")
    check(x.predict([],None,None)[1]["model"][0]=="blocked","blocked")
    check(x.cache_key({"size":"4b"},"judge","a")!=x.cache_key({"size":"1.7b"},"judge","a")
          !=x.cache_key({"size":"1.7b"},"judge","b"),"cache isolation")


def cached(path,key):
    rec=read(path)
    if path.parent.name=="logits":
        # Scores were hashed before JSON sorting. Restore the declared field order.
        fields="ids raw logp mass top ranks gap rank_gap latency_s".split()
        check(set(rec["output"])==set(fields),"score schema")
        rec["output"]={k:rec["output"][k] for k in fields}
    check(rec["key"]==key and digest([key,rec["output"]])==rec["sha256"],"digest")
    return rec["output"]


class Runtime(x.Runtime):
    def __init__(self,meta,snap,ck,readonly):
        super().__init__(meta,snap,ck,readonly)
        self.root=OUT/meta["size"]/"cache"
        self.old={"X":y.OLD/meta["size"]/"cache","Y":OLD/meta["size"]/"cache"}
        self.reuse=Counter()

    def ask(self,task,prompt):
        key=x.cache_key(self.manifest,task,prompt)
        if key not in self.seen:
            for source,base in self.old.items():
                f=base/task/(key+".json")
                if f.exists():
                    check(not (self.root/task/f.name).exists(),"cache shadow")
                    self.seen[key]=cached(f,key)
                    self.reuse[source]+=1
                    return self.seen[key]
        return super().ask(task,prompt)

    def original(self,text):
        key=digest([self.manifest,"choice-v1",text,16])
        return cached(self.old["Y"]/"choice"/(key+".json"),key)

    def base(self):
        if self.model is None:
            self.tok=x.load_tokenizer(self.snap,offline=True)
            self.model=x.load_model(self.snap,None,offline=True)
            self.role="base"
        check(self.role=="base","base only")

    def once(self,task,text,fn):
        key=digest([self.manifest,"ad-v1",task,text,16])
        path=self.root/task/(key+".json")
        if not path.exists():
            check(not self.readonly,"unavailable in audit")
            self.base()
            result=fn()
            save(path,x.compact(dict(key=key,output=result,sha256=digest([key,result])))+"\n",immutable=True)
            self.generated+=1
        output=cached(path,key)
        self.calls[task]+=1
        self.seconds[task]+=output["latency_s"]
        return output

    def free(self,text):
        out=x.generate(self.model,self.tok,text,16,x.Perf(),trace_tokens=True)
        out["first_id"]=out.pop("trace")["ids"][0]
        return out

    def score3(self,text,ids):
        import torch
        inp=self.tok(chat_prompt(self.tok,text), return_tensors="pt").to(self.model.device)
        check(inp["attention_mask"][0,-1].item()==1,"valid last")
        torch.cuda.synchronize()
        start=time.monotonic()
        with torch.inference_mode():
            logits=self.model(**inp,logits_to_keep=1).logits[0,-1].float()
            ok=bool(torch.isfinite(logits).all())
            vals=logits[ids]
            raw=vals.tolist() if ok else None
            logp=vals.log_softmax(-1).tolist() if ok else None
            mass=float(logits.softmax(-1)[ids].sum()) if ok else None
            top=int(logits.argmax()) if ok else None
            ranks=[int((logits>v).sum())+1 for v in vals] if ok else None
            gap=float(vals.topk(2).values.diff().neg()[0]) if ok else None
        torch.cuda.synchronize()
        return dict(ids=ids,raw=raw,logp=logp,mass=mass,top=top,ranks=ranks,gap=gap,
                    rank_gap=sorted(ranks)[1]-min(ranks) if ok else None,
                    latency_s=time.monotonic()-start)


def definitions(rules):
    return {"old":{k:v["text"] for k,v in rules.items()},"new":CFG["new"]}


def plan(texts,tok):
    ids=[tok.encode(a,add_special_tokens=False) for a in ABC]
    check(all(len(v)==1 and tok.decode(v)==a for v,a in zip(ids,ABC)),"single A/B/C")
    ids=[v[0] for v in ids]
    check(len(set(ids))==3,"token collision")
    result={}
    for version,group in texts.items():
        result[version]={}
        for key,text in sorted(group.items()):
            prefixes=[]
            for order in ORD:
                prompt=y.prompt(text,order)
                prefix=tok(chat_prompt(tok,prompt),return_tensors="pt")["input_ids"][0].tolist()
                check(prefix==tok(chat_prompt(tok,y.prompt(text,order)))["input_ids"],"prefix")
                prefixes.append(digest(prefix))
            result[version][key]=prefixes
    check(len({h for v in result.values() for group in v.values() for h in group})==72,"distinct")
    return ids,result


def classification(rt,texts,tok,ids):
    records={}
    for version,group in texts.items():
        records[version]={}
        for key,text in sorted(group.items()):
            answers=[]
            for rotation,order in enumerate(ORD):
                prompt=y.prompt(text,order)
                out=rt.original(prompt) if version=="old" else rt.once("free",prompt,lambda:rt.free(prompt))
                pred,letter,state=y.choice(out,order)
                scores=rt.once("logits",prompt,lambda:rt.score3(prompt,ids))
                check(scores["ids"]==ids,"tokens")
                top=scores["top"]
                # Y retained decoded answers only. Compare the leading decoded token,
                # and audit re-encoding where the first token is recoverable.
                if top is not None:
                    if version=="new":
                        check(top==out["first_id"],"greedy ID")
                        verification="id"
                    else:
                        decoded=tok.decode([top],skip_special_tokens=True)
                        check(out["text"].startswith(decoded),"Y greedy prefix")
                        enc=tok.encode(out["text"],add_special_tokens=False)
                        verification="reencoded" if enc and enc[0]==top else "decoded_prefix"
                else:
                    verification="nonfinite"
                k=pick(scores["raw"])
                answers.append(dict(rotation=rotation,AD1=pred,letter1=letter,state=state,
                                    AD2=order[k] if k is not None else BAD,
                                    letter2=ABC[k] if k is not None else "none",
                                    verification=verification,scores=scores))
            consensus,avg=combine([a["scores"]["logp"] for a in answers])
            target=key.split("-")[1]
            chosen=dict(zip(METHODS,[target,answers[0]["AD1"],answers[0]["AD2"],consensus,literal(text)]))
            records[version][key]=dict(text=text,target=target,rotations=answers,
                                       mean_by_rule=dict(zip(RULES,avg)) if avg else None,chosen=chosen)
            print(version,key,rt.calls["logits"],flush=True)
    rt.unload()
    return records


def rows_for(rt,boards,rules,cells,chosen,ver,methods,archive,seen):
    rows=[]
    for n in LEVELS:
        for b in boards:
            obs=cells[b["id"],n]
            for q in b["tasks"]:
                key=q["zone"]
                gold=rules[key]["table"]
                for m in methods:
                    selected=chosen[key]["chosen"][m]
                    grid=y.zones(x.BOARD,selected) if selected in RULES else None
                    seq,preds=x.predict(obs,grid,rt.ask)
                    code=hashlib.sha256(bytes(seq)).hexdigest() if seq else ""
                    if seq:
                        check(seen.setdefault(code,preds)==preds,"prediction drift")
                    for engine,pred in preds.items():
                        row=x.score(b,q,n,m,obs,grid,gold,"ok","ok" if grid else BAD,seq,engine,pred)
                        row["seq_id"]=code or None
                        if m=="AD0" or (ver=="old" and m=="AD1"):
                            src=archive[n,engine,"Y1" if m=="AD0" else "Y4",q["id"]]
                            check(all(row[k]==src[k] for k in row if k!="group"),"Y replay "+q["id"]+" "+m)
                        row.update(version=ver,selected=selected,
                                   wrong_correct=bool(grid and not row["zone_ok"] and row["strict"]))
                        rows.append(row)
    return rows


def setup(size,freeze=False):
    tests()
    y.OUT=OUT/"dependency"
    boards,rules,meta,snap,ck,*_=y.setup(size)
    check(set(rules)==set(CFG["new"]) and y.CFG["inputs_sha256"]==CFG["input"]
          and y.CFG["choice_tokens"]==16,"design")
    public=OLD/size/"public"
    check(x.file_sha(public/"report.json")==CFG["Y"][size],"Y report")
    r=read(public/"report.json")
    check(r["manifest"]==meta and r["config"]==y.CFG,"Y model")
    for f,h in r["csv_sha256"].items():
        check(x.file_sha(public/f)==h,"Y file")
    check(x.file_sha(OLD/"geometry.json")==r["geometry_sha256"],"Y geometry")
    matches=read(OLD/"geometry.json")["records"]
    assigned={(v["board"],int(v["noise"])):v["assigned_rc"] for v in
              csv.DictReader((public/"matching.csv").open())}
    cells={}
    archive={}
    for n in LEVELS:
        for b in boards:
            key=b["id"],n
            obs=y.fit(b["xy"][str(n)])[0]
            ref=matches[b["id"]+"-"+str(n)]
            check(obs==list(map(tuple,ref["cells"])) and sorted(obs)==x.BOARD.all_rc()
                  and digest(b["xy"][str(n)])==ref["signature"],"Y1 rematch")
            check(" ".join(str(a)+str(c) for a,c in obs)==assigned[key],"Y1 release")
            check(n or obs==x.by_step(b["grid"]),"clean")
            check(sum(q["expected"]["first_step"] is not None for q in b["tasks"])==1,"pair")
            cells[key]=obs
        for engine in ("model","program"):
            for row in y.old_csv(public/f"{n}-{engine}.csv"):
                if row["group"] in ("Y1","Y4"):
                    row["seq_id"]=r["sequence_ids"].get(str(row["seq_id"]))
                    archive[n,engine,row["group"],row["task"]]=row
    check(len(archive)==384,"Y rows")
    rt=Runtime(meta,snap,ck,True)
    choice,old=y.choose_rules(rules,rt.original)
    check(old==r["choice"],"36 Y choices")
    prior={k:dict(chosen=dict(AD0=v["target"],AD1=v["answers"][0]["prediction"]))
           for k,v in old["records"].items()}
    replay=rows_for(rt,boards,rules,cells,prior,"old",METHODS[:2],archive,{})
    check(len(replay)==384 and not rt.generated and not rt.calls["judge"],"Y replay")
    tok=x.load_tokenizer(snap,offline=True)
    texts=definitions(rules)
    ids,prefixes=plan(texts,tok)
    blind={k:{"text":v["text"]} for k,v in rules.items()}
    check(plan(definitions(blind),tok)==(ids,prefixes),"no geometry")
    # Freeze public inputs and scoring before any new forward.
    inputs=dict(words=texts,orders=ORD,definitions=y.CFG["definitions"],
                boards=[dict(board=b["id"],tasks=b["tasks"],assigned={
                    str(n):cells[b["id"],n] for n in LEVELS}) for b in boards])
    ip=ROOT/"configs/ad-inputs.json"
    if freeze:
        put(ip,inputs)
    check(read(ip)==json.loads(json.dumps(inputs)),"input lock")
    planfile=ROOT/("configs/ad-"+size+".json")
    manifest=dict(parent=CFG["parent"],x=CFG["input"],y=CFG["Y"][size],
                  inputs=x.file_sha(ip),config=x.file_sha(ROOT/"configs/ad-v1.json"),
                  model=meta,ids=ids,prefix_hashes=prefixes,scoring=CFG["scoring"],
                  replay=digest(replay),choices=digest(old))
    if freeze:
        put(planfile,manifest)
    check(read(planfile)==manifest,"frozen plan")
    print("preflight",size,ids,"36 Y choices, 384 Y rows",dict(rt.reuse),x.file_sha(planfile))
    return boards,rules,cells,archive,texts,tok,ids,meta,snap,ck


def stats(records):
    def measure(values):
        matrix={k:{p:0 for p in (*RULES,BAD)} for k in RULES}
        for key,value in values.items():
            matrix[records[key]["target"]][value]+=1
        return dict(hit=sum(matrix[k][k] for k in RULES),
                    invalid=sum(matrix[k][BAD] for k in RULES),matrix=matrix)
    stats={}
    for m in METHODS:
        stats[m]=measure({k:v["chosen"][m] for k,v in records.items()})
        if m in ("AD1","AD2"):
            allthree=consistent=0
            orders=[]
            for j in range(3):
                rot={k:v["rotations"][j] for k,v in records.items()}
                orders.append(dict(**measure({k:v[m] for k,v in rot.items()}),
                                   letters=dict(Counter(v["letter"+m[-1]] for v in rot.values()))))
            for v in records.values():
                preds=[a[m] for a in v["rotations"]]
                allthree+=preds==[v["target"]]*3
                consistent+=len(set(preds))==1 and BAD not in preds
            stats[m].update(orders=orders,all_three=allthree,consistent=consistent)
    for tag,covered in (("covered",True),("uncovered",False)):
        part={k:v for k,v in records.items() if (v["chosen"]["AD4"]!=BAD)==covered}
        stats[tag]=dict(n=len(part),**{m:sum(v["chosen"][m]==v["target"] for v in part.values()) for m in METHODS})
    for tag,sign in (("gain",1),("loss",-1)):
        stats[tag]=[k for k,v in records.items() if
                    int(v["chosen"]["AD3"]==v["target"])-int(v["chosen"]["AD2"]==v["target"])==sign]
    return stats


def metrics(rows):
    out={}
    winners={}
    for m in METHODS:
        part=[r for r in rows if r["group"]==m]
        grouped={}
        for r in part:
            grouped.setdefault(r["board"],[]).append(r)
        check(len(grouped)==24 and all(len(v)==2 for v in grouped.values()),"pairs")
        winners[m]={b for b,pair in grouped.items() if all(r["strict"] for r in pair)}
        same=sum(a["selected"]==b["selected"]!=BAD for a,b in grouped.values())
        out[m]=dict(pairs=len(winners[m]),same=same,**{k:sum(bool(r[k]) for r in part)
                    for k in ("strict","false_alarm","missed","first","full","blocked",
                              "judge_invalid","wrong_correct")})
    out["AD3"]["vs"]={m:dict(gain=sorted(winners["AD3"]-winners[m]),
                                  loss=sorted(winners[m]-winners["AD3"]))
                       for m in METHODS if m!="AD3"}
    return out


def run(size,args,readonly):
    boards,rules,cells,archive,texts,tok,ids,meta,snap,ck=args
    rt=Runtime(meta,snap,ck,readonly)
    start=time.monotonic()
    records=classification(rt,texts,tok,ids)
    seen={}
    rows=[]
    for v,group in records.items():
        rows.extend(rows_for(rt,boards,rules,cells,group,v,METHODS,archive,seen))
    rt.unload()
    check(len(rows)==1920 and rt.calls["logits"]==72 and rt.calls["free"]==36,"coverage")
    requests=sum(bool(r["seq_id"]) for r in rows if r["engine"]=="model")
    check(len(seen)==len(rt.seen)==rt.calls["judge"]+sum(rt.reuse.values())<=144
          and requests==len(seen)+rt.hits["judge"],"cache")
    report={}
    for ver in records:
        report[ver]=dict(selection=stats(records[ver]),results={})
        for n in LEVELS:
            report[ver]["results"][str(n)]={e:metrics([r for r in rows if
                (r["version"],r["noise"],r["engine"])==(ver,n,e)]) for e in ("model","program")}
    dest=OUT/size/"public"
    timer=OUT/size/"timing.json"
    if not timer.exists():
        check(not readonly,"timer")
        put(timer,dict(elapsed=time.monotonic()-start))
    put(dest/"choices.json",records)
    y.publish(dest/"scores.csv",rows)
    diff={k:v for k,v in seen.items() if v["model"]!=v["program"]}
    verify=Counter(a["verification"] for g in records.values() for d in g.values() for a in d["rotations"])
    report.update(model=meta,manifest=x.file_sha(LOCK),requests=requests,unique=len(seen),
                  duplicates=rt.hits["judge"],reused=dict(rt.reuse),calls=dict(rt.calls),
                  old_free=36,seconds=dict(rt.seconds),verification=dict(verify),
                  elapsed=read(timer)["elapsed"],disagree=diff,
                  sha256={k:x.file_sha(dest/k) for k in ("choices.json","scores.csv")})
    put(dest/"report.json",report)
    print("VERIFIED",size,requests,len(seen),rt.reuse,rt.calls,"fresh",rt.generated)


if __name__=="__main__":
    action,size=sys.argv[1:]
    check(size in CFG["Y"] and action in ("freeze","check","run","audit"),"args")
    if action=="freeze":
        for s in CFG["Y"]:
            setup(s,True)
        put(LOCK,{s:x.file_sha(ROOT/("configs/ad-"+s+".json")) for s in CFG["Y"]})
    else:
        check(read(LOCK)=={s:x.file_sha(ROOT/("configs/ad-"+s+".json")) for s in CFG["Y"]},"lock")
        prepared=setup(size)
        if action!="check":
            run(size,prepared,action=="audit")

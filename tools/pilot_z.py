"""Z: stage-stratified paired synthetic localization. No training or rule inference."""
import csv
import hashlib
import io
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from tools import pilot_y as y
from boltcheck.stages.y_match import cents,fit

x=y.x
check=x.check
OUT=ROOT/"runs/three_stage/z-v1"
Y=Path(os.environ.get("Y_RUN",ROOT.parent/"LLM-Bolt-Process-Detection-Y/runs/three_stage/y-v1"))
CFG=y.read_json(ROOT/"configs/z-v1.json")
LOCK=ROOT/"configs/z-inputs.sha256"
GROUPS=["clean"]+[f"r{int(r*100)}f{k}" for r in CFG["rho"] for k in CFG["prefix"]]
BANDS=["1-8","9-16","17-32","33-48"]
CELLS=x.BOARD.all_rc()
KINDS=["invalid","miss","early","late","position","evidence","exact"]


def compact(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"))+"\n"


def sha(v):
    return hashlib.sha256(v).hexdigest()


def put(path,body):
    if path.exists():
        check(not path.is_symlink() and path.read_bytes()==body.encode(),"immutable "+path.name)
    else:
        y.save(path,body,immutable=True)


def verify(order,table,want):
    seq=x.ranks(order,table)
    p=next(((i+1,j+1) for i in range(64) for j in range(i+1,64)
            if seq[i]>seq[j]),(None,None))
    grid=[[0]*8 for _ in range(8)]
    for k,(r,c) in enumerate(order,1):
        grid[r-1][c-1]=k
    v=x.truth(grid,table)
    check(p==(v["first_step"],v["evidence_step"])==x.locate(seq) and p[0]==want,"truth")
    check(v["first_rc"]==(list(order[want-1]) if want else None),"rc")
    return p[1]


def sample(rng):
    # One draw per physical hole and axis shared across both rho settings.
    frames={g:[] for g in ("0","75")}
    clean=[]
    for rc in CELLS:
        xy=x.BOARD.coord_of(*rc)
        clean.append([cents(v) for v in xy])
        z=[[rng.gauss(0,1) for _ in range(6)] for _ in range(2)]
        for rho in CFG["rho"]:
            values=[]
            for t in range(1,6):
                values.append([cents(round(v+CFG["sigma"]*x.BOARD.spacing*(
                    math.sqrt(rho)*z[a][0]+math.sqrt(1-rho)*z[a][t]),2))
                    for a,v in enumerate(xy)])
            frames[str(int(100*rho))].append(values)
    return clean,frames


def mean(values,k):
    # No half-cent ties are possible for an odd denominator.
    result=[(sum(q)+k//2)//k for q in zip(*values[:k])]
    check(result==[round(sum(q)/k) for q in zip(*values[:k])],"prefix mean")
    return result


def match(points):
    xy=[(a/100,b/100) for a,b in points]
    duplicates=len(xy)-len(set(xy))
    if duplicates:
        return dict(duplicates=duplicates,assigned=[],ambiguous=[])
    assigned,info=fit(xy)
    perm=list(range(64))
    random.Random(893).shuffle(perm)
    other,diagnostic=fit([xy[i] for i in perm])
    check(other==[assigned[i] for i in perm] and
          sorted(perm[i-1]+1 for i in diagnostic["ambiguous_steps"])==info["ambiguous_steps"],"permutation")
    check(sorted(assigned)==CELLS,"bijection")
    return dict(duplicates=0,assigned=assigned,ambiguous=info["ambiguous_steps"])


def make():
    rng=random.Random(CFG["seed"])
    pairs=[]
    for rule in ("ring","row","col"):
        table=y.zones(x.BOARD,rule)
        by_batch=x.ranks(CELLS,table)
        for j,i in enumerate(CFG["targets"]["ring" if rule=="ring" else "line"]):
            good=[]
            for rank in range(1,5):
                batch=[c for c,r in zip(CELLS,by_batch) if r==rank]
                rng.shuffle(batch)
                good.extend(batch)
            ranks=x.ranks(good,table)
            swap=ranks.index(ranks[i-1]+1)+8
            check(i<swap<=64 and ranks[swap-1]==ranks[i-1]+1,"next batch")
            bad=good.copy()
            bad[i-1],bad[swap-1]=bad[swap-1],bad[i-1]
            check(sorted(good)==sorted(bad)==CELLS and sum(a!=b for a,b in zip(good,bad))==2,"swap")
            verify(good,table,None)
            witness=verify(bad,table,i)
            clean,frames=sample(rng)
            obs={"clean":clean}
            for r,values in frames.items():
                for k in CFG["prefix"]:
                    obs[f"r{r}f{k}"]=[mean(t,k) for t in values]
            check(list(obs)==GROUPS,"groups")
            # Scramble physical IDs before fitting. Reapply IDs only after fitting.
            idx=list(range(64))
            random.Random(902+len(pairs)).shuffle(idx)
            matches={}
            for name,points in obs.items():
                m=match([points[k] for k in idx])
                if m["assigned"]:
                    inv=dict(zip(idx,m["assigned"]))
                    m["assigned"]=[inv[k] for k in range(64)]
                    m["ambiguous"]=sorted(idx[k-1]+1 for k in m["ambiguous"])
                matches[name]=m
            check(matches["clean"]["assigned"]==CELLS,"clean round trip")
            p=dict(id=f"z{len(pairs)+1:02}",rule=rule,band=BANDS[j//4],i=i,j=witness,swap=swap,
                   table=table,clean=clean,frames=frames,match=matches)
            for kind,order in (("good",good),("bad",bad)):
                p[kind]=[CELLS.index(c)+1 for c in order]
                for group,points in obs.items():
                    ordered=[points[h-1] for h in p[kind]]
                    check(dict(zip(p[kind],ordered))==dict(enumerate(points,1)),"shared")
                    if matches[group]["assigned"]:
                        cells=[matches[group]["assigned"][h-1] for h in p[kind]]
                        # Same association after sorting by observation, independent of timing.
                        check(cells==fit([(a/100,b/100) for a,b in ordered])[0],"event order")
            pairs.append(p)
    check(Counter(p["band"] for p in pairs)==dict.fromkeys(BANDS,12),"strata")
    return pairs


def encode(seq):
    return sha(bytes(seq)) if seq else ""


def overlap(pairs):
    bases=[encode(x.ranks([CELLS[h-1] for h in p[k]],p["table"]))
           for p in pairs for k in ("good","bad")]
    actual=[encode(x.ranks([m["assigned"][h-1] for h in p[k]],p["table"]))
            for p in pairs for m in p["match"].values() if m["assigned"] for k in ("good","bad")]
    stats={}
    for name,ids in (("clean",bases),("all",actual)):
        d=stats[name]=dict(rows=len(ids),distinct=len(set(ids)),frequencies=dict(Counter(Counter(ids).values())))
        for size in CFG["y_reports"]:
            f=Y/size/"public/report.json"
            check(x.file_sha(f)==CFG["y_reports"][size],"Y release")
            previous=set(y.read_json(f)["sequence_ids"].values())
            q=y.OLD/"verified"/size/"report.json"
            check(x.file_sha(q)==y.CFG["report_sha256"][size],"X release")
            old=y.read_json(q)["sequence_audit"]["by_task"]
            prior={v for t in old.values() for n in x.LEVELS for v in t[str(n)].values() if v}
            check(len(prior)==y.read_json(q)["sequence_audit"]["unique"]["all"]["total"],"X inputs")
            for label,s in (("X",prior),("Y",previous),("union",prior|previous)):
                d[label+size]=len(set(ids)&s)
    return stats


def prepare(freeze):
    pairs=make()
    # Freeze both physical inputs and point-wise assignments before any inference.
    sums={}
    for i,band in enumerate(BANDS):
        f=OUT/"shared"/f"band-{i+1}.json"
        put(f,compact([p for p in pairs if p["band"]==band]))
        sums[f.name]=x.file_sha(f)
    sums["z-v1.json"]=x.file_sha(ROOT/"configs/z-v1.json")
    f=OUT/"shared"/"manifest.json"
    put(f,compact(dict(sha256=sums,overlap=overlap(pairs))))
    sig=x.file_sha(f)
    if freeze:
        put(LOCK,sig+"\n")
    check(LOCK.read_text().strip()==sig,"frozen data")
    print("manifest",sig,"overlap",y.read_json(f)["overlap"]["all"])
    return pairs

class Runtime(x.Runtime):
    def __init__(self,meta,snap,ck,readonly):
        super().__init__(meta,snap,ck,readonly)
        size=meta["size"]
        self.root=OUT/size/"cache"
        self.old={"X":y.OLD/size/"cache/judge","Y":Y/size/"cache/judge"}
        self.used=Counter()

    def ask(self,task,text):
        check(task=="judge","only judge")
        key=x.cache_key(self.manifest,task,text)
        if key not in self.seen:
            for label,root in self.old.items():
                file=root/(key+".json")
                if file.is_file():
                    check(not (self.root/task/file.name).exists(),"duplicate")
                    rec=y.read_json(file)
                    check(rec["key"]==key and y.digest([key,rec["output"]])==rec["sha256"],"digest")
                    self.used[label]+=1
                    self.seen[key]=rec["output"]
                    return self.seen[key]
        return super().ask(task,text)


def samples(pairs):
    for group in GROUPS:
        for p in pairs:
            m=p["match"][group]
            for kind in ("good","bad"):
                order=p[kind]
                gold=[CELLS[h-1] for h in order]
                cells=[m["assigned"][h-1] for h in order] if m["assigned"] else None
                yield group,p,kind,gold,cells


def score(p,kind,group,gold,cells,seq,engine,pred,program):
    status,i,j=pred
    a,b=(p["i"],p["j"]) if kind=="bad" else (None,None)
    good=status=="ok"
    rc=cells[i-1] if i else (None,None)
    target=gold[a-1] if a else (None,None)
    if not good:
        label="invalid"
    elif not a:
        label="false_alarm" if i else "exact"
    elif i is None:
        label="miss"
    elif i!=a:
        label="early" if i<a else "late"
    elif target!=rc:
        label="position"
    else:
        label="exact" if j==b else "evidence"
    def wrong(k):
        return int(cells[k-1]!=gold[k-1]) if k and cells else None
    return dict(pair=p["id"],band=p["band"],rule=p["rule"],group=group,kind=kind,engine=engine,
                seq_id=encode(seq),truth_seq=encode(x.ranks(gold,p["table"])),status=status,
                i=i,j=j,r=rc[0],c=rc[1],true_i=a,true_j=b,true_r=target[0],true_c=target[1],
                error=label,first=int(bool(good and a and a==i)),strict=int(label=="exact"),
                cells=sum(q==r for q,r in zip(gold,cells or [])),wrong_i=wrong(a),wrong_j=wrong(b),
                wrong_predicted=wrong(i),fake_early=int(bool(a and program[1] and program[1]<a)),
                agree=int(pred==program),ambiguous=int(bool(p["match"][group]["ambiguous"])),
                duplicates=p["match"][group]["duplicates"])


def summarize(rows,n):
    ok={r["pair"]:r for r in rows if r["kind"]=="good"}
    bad={r["pair"]:r for r in rows if r["kind"]=="bad"}
    check(len(rows)==2*n and ok.keys()==bad.keys() and len(ok)==n,"denominator")
    check(all(ok[k]["cells"]==bad[k]["cells"] for k in ok),"shared geometry")
    count=Counter(r["error"] for r in bad.values())
    check(sum(count[k] for k in KINDS)==n,"error accounting")
    return dict(cells=sum(r["cells"] for r in ok.values()),boards=sum(r["cells"]==64 for r in ok.values()),
                ambiguous=sum(r["ambiguous"] for r in ok.values()),duplicates=sum(bool(r["duplicates"]) for r in ok.values()),
                false_alarm=sum(r["error"]=="false_alarm" for r in ok.values()),
                invalid_good=sum(r["error"]=="invalid" for r in ok.values()),
                alarm_mismatch=sum(r["error"]=="false_alarm" and r["wrong_predicted"]==1 for r in ok.values()),
                pairs=sum(ok[k]["strict"]*bad[k]["strict"] for k in ok),
                **{k:sum(r[k] or 0 for r in bad.values()) for k in ("first","wrong_i","wrong_j","fake_early")},
                **{k:count[k] for k in KINDS})


def changes(before,after):
    def ids(rows,key):
        return {r["pair"] for r in rows if r["error"]==key and (key!="exact" or r["kind"]=="bad")}
    result={}
    for key in ("false_alarm","early","exact"):
        a,b=ids(before,key),ids(after,key)
        result[key]=dict(removed=sorted(a-b),added=sorted(b-a))
    return result


def run(action,size,pairs):
    y.OUT=OUT/"dependencies"
    _,_,meta,snap,ck,_,_=y.setup(size)
    check(meta==y.read_json(Y/size/"public/report.json")["manifest"],"Y model")
    root=OUT/size
    y.immutable_json(root/"manifest.json",dict(config=CFG,inputs=LOCK.read_text().strip(),model=meta))
    rt=Runtime(meta,snap,ck,action!="run")
    dest=root/"public"
    stats=y.read_json(OUT/"shared/manifest.json")["overlap"]["all"]
    if action=="check":
        keys=set()
        for group,p,kind,gold,cells in samples(pairs):
            if cells:
                prompt=x.main_prompt(x.ranks(cells,p["table"]))
                key=x.cache_key(meta,"judge",prompt)
                keys.add(key)
                if any((f/(key+".json")).is_file() for f in rt.old.values()):
                    rt.ask("judge",prompt)
        check(len(keys)==stats["distinct"] and len(rt.seen)==stats["union"+size],"cache coverage")
        check(rt.generated==0,"precheck")
        print("checked",size,len(keys),rt.used,"expected calls",len(keys)-len(rt.seen))
        return
    rows=[]
    unique={}
    for group,p,kind,gold,cells in samples(pairs):
        seq,preds=x.predict(cells,p["table"],rt.ask)
        if seq:
            sid=encode(seq)
            item=(preds["program"],preds["model"])
            check(unique.setdefault(sid,item)==item,"repeat mismatch")
        for e in ("model","program"):
            rows.append(score(p,kind,group,gold,cells,seq,e,preds[e],preds["program"]))
    rt.unload()
    check(len(rows)==1344 and len(unique)==stats["distinct"]==len(rt.seen),"inventory")
    check(sum(rt.used.values())==stats["union"+size] and
          rt.calls["judge"]+sum(rt.used.values())==len(unique),"reuse")
    check(rt.hits["judge"]+len(unique)==stats["rows"],"duplicates")
    report=dict(model=meta,inputs_sha256=LOCK.read_text().strip(),reuse=dict(rt.used),calls=rt.calls["judge"],
                repeated=rt.hits["judge"],tokens=rt.tokens["judge"],seconds=rt.seconds["judge"],
                unique=len(unique),agreement=sum(a==b for a,b in unique.values()),
                disagree=sorted(k for k,(a,b) in unique.items() if a!=b),
                sections={},changes={},sha256={})
    for group in GROUPS:
        part=[r for r in rows if r["group"]==group]
        buf=io.StringIO()
        writer=csv.DictWriter(buf,list(part[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(part)
        file=dest/(group+".csv")
        put(file,buf.getvalue())
        report["sha256"][file.name]=x.file_sha(file)
        for engine in ("program","model"):
            key=group+"-"+engine
            selected=[r for r in part if r["engine"]==engine]
            detail={"all":summarize(selected,48)}
            for band in BANDS:
                detail[band]=summarize([r for r in selected if r["band"]==band],12)
            report["sections"][key]=detail
            if group[-1] in "35":
                base=[r for r in rows if r["group"]==group[:-1]+"1" and r["engine"]==engine]
                report["changes"][key]=changes(base,selected)
    put(dest/"report.json",compact(report))
    print("VERIFIED",size,rt.calls,rt.used,len(unique),report["agreement"],"fresh",rt.generated)


if __name__=="__main__":
    action,size=sys.argv[1:]
    check(action in ("freeze","check","run","audit") and size in CFG["y_reports"],"arguments")
    data=prepare(action=="freeze")
    run("check" if action=="freeze" else action,size,data)

"""AA. Replay Z and triage new observations without changing predictions."""
import csv
import io
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from tools import pilot_z as z
from tools import aa_screen as screen

y=z.y
x=z.x
check=x.check
read=y.read_json
CFG=read(ROOT/"configs/aa-v1.json")
OUT=ROOT/"runs/three_stage/aa-v1"
LOCK=ROOT/"configs/aa-manifest.json"
OLD=ROOT.parent/"LLM-Bolt-Process-Detection-Z/runs/three_stage/z-v1"
METHODS=("AA0","AA1","AA2")
COHORTS=CFG["tie_order"]
PREFIX=CFG["prefix"]


def dump_csv(path,rows):
    buf=io.StringIO()
    w=csv.DictWriter(buf,list(rows[0]),lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    z.put(path,buf.getvalue())


def zdata():
    mf=OLD/"shared/manifest.json"
    check(x.file_sha(mf)==CFG["manifest"]==z.LOCK.read_text().strip(),"Z inputs")
    pairs=[]
    for name,fp in read(mf)["sha256"].items():
        f=(ROOT/"configs" if name=="z-v1.json" else OLD/"shared")/name
        check(x.file_sha(f)==fp,"Z file")
        if name.startswith("band"):
            pairs.extend(read(f))
    pairs.sort(key=lambda p:p["id"])
    check([p["id"] for p in pairs]==[f"z{i:02}" for i in range(1,49)],"Z order")
    archive={}
    for size,h in CFG["reports"].items():
        folder=OLD/size/"public"
        check(x.file_sha(folder/"report.json")==h,"Z release")
        report=read(folder/"report.json")
        check(report["inputs_sha256"]==CFG["manifest"] and
              report["model"]==read(OLD/size/"manifest.json")["model"],"Z model")
        check(len(report["sha256"])==7,"Z groups")
        archive[size]={}
        for name,fp in report["sha256"].items():
            f=folder/name
            check(x.file_sha(f)==fp,"Z CSV")
            with f.open() as source:
                part=list(csv.DictReader(source))
            check(len(part)==192,"Z row count")
            for r in part:
                key=(r["pair"],r["kind"],r["group"],r["engine"])
                archive[size][key]=r
        check(len(archive[size])==1344,"Z duplicates")
    return pairs,archive


def setup(size):
    y.OUT=OUT/"dependency"
    _,_,meta,snap,ck,_,_=y.setup(size)
    check(meta==read(OLD/size/"public/report.json")["model"]==read(z.Y/size/"public/report.json")["manifest"],"weights")
    check(len(list((OLD/size/"cache/judge").glob("*.json")))==115,"Z cache")
    return meta,snap,ck


def make(pairs,freeze):
    stream=random.Random(CFG["tie_seed"])
    tie={}
    for name in COHORTS:
        tie[name]=list(range(96))
        stream.shuffle(tie[name])
    check(len(set(tuple(v) for v in tie.values()))==4,"tie streams")
    data={}
    shared=OUT/"shared"
    for name in COHORTS:
        old=name.startswith("old")
        if not old:
            check(int(name) in CFG["new_seeds"],"seed")
            rng=random.Random(int(name))
        rho="0" if name=="old0" else "75"
        part=[]
        for p in pairs:
            frames=p["frames"][rho] if old else z.sample(rng)[1][rho]
            matches={}
            for k in PREFIX:
                g="r"+rho+"f"+str(k)
                points=[z.mean(t,k) for t in frames]
                # The solver receives a point set in event order only.
                per_step=[]
                for kind in ("good","bad"):
                    xy=[points[q-1] for q in p[kind]]
                    result=z.match(xy)
                    per_step.append({q:cell for q,cell in zip(p[kind],result["assigned"])})
                check(per_step[0]==per_step[1],"matching not equivariant")
                m=dict(assigned=[per_step[0][i] for i in range(1,65)] if per_step[0] else [],
                       ambiguous=sorted(p["bad"][j-1] for j in result["ambiguous"]),
                       duplicates=result["duplicates"])
                if old:
                    check(z.compact(m)==z.compact(p["match"][g]),"Z replay geometry")
                matches[g]=m
            part.append(dict(id=p["id"],frames=frames,match=matches))
        if not old:
            z.put(shared/(name+".json"),z.compact(part))
        data[name]=part
    check(z.CFG["sigma"]==0.30 and CFG["rho"]==0.75 and PREFIX==[1,3,5],"protocol")
    manifest=dict(config_sha256=x.file_sha(ROOT/"configs/aa-v1.json"),z_manifest=CFG["manifest"],
                  z_reports=CFG["reports"],tie=tie,shared={str(n)+".json":x.file_sha(shared/(str(n)+".json"))
                  for n in CFG["new_seeds"]})
    if freeze:
        z.put(LOCK,z.compact(manifest))
    check(manifest==read(LOCK),"AA frozen manifest")
    print("manifest",x.file_sha(LOCK))
    return data,tie


def events(pairs,data,name):
    for p,record in zip(pairs,data[name]):
        check(p["id"]==record["id"],"index")
        for kind in ("good","bad"):
            ids=p[kind]
            gold=[z.CELLS[h-1] for h in ids]
            for g,m in record["match"].items():
                xy=[z.mean(record["frames"][h-1],int(g[-1])) for h in ids]
                cells=[m["assigned"][h-1] for h in ids] if m["assigned"] else None
                yield dict(p,match=record["match"]),kind,g,gold,xy,cells


def replay(archive,p,kind,g,cells):
    seq=x.ranks(cells,p["table"]) if cells else None
    preds={}
    for e in ("model","program"):
        r=archive[p["id"],kind,g,e]
        check(z.encode(seq)==r["seq_id"],"Z sequence")
        preds[e]=(r["status"],int(r["i"]) if r["i"] else None,int(r["j"]) if r["j"] else None)
    check(screen.answer(preds["program"],cells)==screen.program(cells,p["table"]),"Z program")
    return seq,preds


def runtime(prepared,readonly):
    meta,snap,ck=prepared
    rt=z.Runtime(meta,snap,ck,readonly)
    rt.root=OUT/meta["size"]/"cache"
    rt.old["Z"]=OLD/meta["size"]/"cache/judge"
    return rt


def preflight(pairs,data,archive,prepared):
    screen.tests()
    rt=runtime(prepared,True)
    ids=set()
    base=[]
    for name in COHORTS:
        for p,kind,g,gold,xy,cells in events(pairs,data,name):
            if name.startswith("old"):
                seq,preds=replay(archive,p,kind,g,cells)
                for e in preds:
                    row=z.score(p,kind,g,gold,cells,seq,e,preds[e],preds["program"])
                    ref=archive[p["id"],kind,g,e]
                    check({k:"" if v is None else str(v) for k,v in row.items()}==ref,"Z row replay")
                    if name=="old75" and g.endswith("5") and e=="model":
                        base.append(row)
            elif cells:
                prompt=x.main_prompt(x.ranks(cells,p["table"]))
                key=x.cache_key(rt.manifest,"judge",prompt)
                ids.add(key)
                if any((d/(key+".json")).exists() for d in rt.old.values()):
                    rt.ask("judge",prompt)
            if g.endswith("5") and cells and p["id"] in ("z13","z14","z25") and kind=="bad":
                opts=screen.candidates(xy,cells,screen.grid(xy),p["table"])
                screen.validate(xy,cells,p["table"],opts)
                if name=="old75" and p["id"]=="z25":
                    a,b=cells.index((2,5)),cells.index((2,6))
                    other=list(cells)
                    other[a],other[b]=other[b],other[a]
                    orig,new=(screen.program(q,p["table"]) for q in (cells,other))
                    check(orig[1:]==(17,2,5,18) and new[1:]==(17,2,6,18),"position only")
    s=z.summarize(base,48)
    check([s[k] for k in ("false_alarm","early","position","pairs")]==[16,10,1,31],"Z baseline")
    check(rt.generated==0 and len(ids)<=576,"check mode")
    print("Z replay OK 16 10 1 31, distinct",len(ids),"reused",rt.used,"expected",len(ids)-len(rt.seen))

def diag(d,gold,cells,truth):
    if not d:
        return dict(mutual=False,restores=False)
    a,b=d["a"]-1,d["b"]-1
    return dict(mutual=cells[a]==gold[b] and cells[b]==gold[a],restores=d["after"]==truth)


def counts(records):
    return dict(Counter(r["error"] for r in records if r["error"]!="exact"))


def metrics(records):
    return dict(total=len(records),errors=counts(records),wrong=sum(r["error"]!="exact" for r in records))


def report(records,permutation):
    check(len(records)==96,"budget denominator")
    late=[r for r in records if r["late_band"]]
    check(len(late)==24,"late denominator")
    out=dict(baseline=metrics(records),late=metrics(late),methods={},changes={})
    for m,method in enumerate(METHODS):
        scores=[r["scores"][m] for r in records]
        order=screen.order(scores,permutation)
        for rank,i in enumerate(order,1):
            records[i]["rank"][method]=rank
        method_stats=out["methods"][method]={}
        if m:
            method_stats["evaluation"]=evaluation(records,m)
        for n in CFG["budget"]:
            threshold=scores[order[n-1]]
            above=[r for r,v in zip(records,scores) if v<threshold]
            tied=[r for r,v in zip(records,scores) if v==threshold]
            slots=n-len(above)
            hit=lambda rows:sum(r["error"]!="exact" for r in rows)
            selected=[records[k] for k in order[:n]]
            remaining=[records[k] for k in order[n:]]
            stats=dict(selected=metrics(selected),remaining=metrics(remaining),
                       selected_correct=n-hit(selected),random_expected=n*hit(records)/96,
                       threshold=str(threshold),boundary_size=len(tied),boundary_slots=slots,
                       boundary_errors=hit(tied),tie_expected=hit(above)+slots*hit(tied)/len(tied),
                       selected_late=metrics([r for r in selected if r["late_band"]]),
                       remaining_late=metrics([r for r in remaining if r["late_band"]]))
            if m:
                stats["evaluation"]=evaluation(selected,m)
            method_stats[str(n)]=stats
    for n in CFG["budget"]:
        sets={m:{r["id"] for r in records if r["rank"][m]<=n and r["error"]!="exact"} for m in METHODS}
        out["changes"][str(n)]={m:dict(gain=sorted(sets["AA2"]-sets[m]),loss=sorted(sets[m]-sets["AA2"]))
                               for m in METHODS[:2]}
    return out


def evaluation(rows,m):
    wrong=[r for r in rows if r["error"]!="exact"]
    def tally(sub):
        return dict(total=len(sub),candidate=sum(bool(r["opts"][m-1]) for r in sub),
                    mutual=sum(r["diag"][m-1]["mutual"] for r in sub),
                    restores=sum(r["diag"][m-1]["restores"] for r in sub),
                    tied=sum(bool(r["opts"][m-1] and r["opts"][m-1]["ties"]>1) for r in sub))
    return dict(all=tally(rows),wrong=tally(wrong))


def diagnose(p,kind,gold,cells,windows,raw,opts,scores):
    truth=screen.program(gold,p["table"])
    return dict(id=p["id"]+"-"+kind,late_band=kind=="bad" and p["i"]>=17,
                error=raw["error"],windows=windows,opts=opts,scores=scores,rank={},
                diag=[diag(d,gold,cells,truth) for d in opts])


def run(pairs,data,tie,archive,prepared,readonly):
    meta=prepared[0]
    size=meta["size"]
    dest=OUT/size/"public"
    rt=runtime(prepared,readonly)
    summaries={}
    unique={}
    elapsed=0
    for name in COHORTS:
        rows=[]
        records=[]
        windows=[]
        for p,kind,g,gold,xy,cells in events(pairs,data,name):
            if name.startswith("old"):
                seq,preds=replay(archive,p,kind,g,cells)
            else:
                seq,preds=x.predict(cells,p["table"],rt.ask)
                if seq:
                    key=z.encode(seq)
                    check(unique.setdefault(key,preds)==preds,"duplicate")
            for e in ("model","program"):
                row=z.score(p,kind,g,gold,cells,seq,e,preds[e],preds["program"])
                rows.append(row)
            windows.append(screen.answer(preds["model"],cells))
            if g.endswith("5"):
                check(len(windows)==3,"windows")
                start=time.monotonic()
                opts,scores=screen.screen(xy,cells,screen.grid(xy),p["table"],windows)
                records.append(diagnose(p,kind,gold,cells,windows,rows[-2],opts,scores))
                elapsed+=time.monotonic()-start
                windows=[]
        check(len(rows)==576 and len(records)==96,"coverage")
        summary=report(records,tie[name])
        summary["window_metrics"]={g+"-"+e:z.summarize([r for r in rows if r["group"]==g and r["engine"]==e],48)
                   for g in sorted({r["group"] for r in rows}) for e in ("program","model")}
        summary["agree"]=sum(r["agree"] for r in rows if r["engine"]=="model")
        summaries[name]=summary
        for record in records:
            record["scores"]=list(map(str,record["scores"]))
        dump_csv(dest/(name+".csv"),rows)
        z.put(dest/(name+".json"),z.compact(records))
        print("screened",name,summary["baseline"])
    rt.unload()
    check(len(unique)==len(rt.seen)==sum(rt.used.values())+rt.calls["judge"],"cache counts")
    check(len(unique)+rt.hits["judge"]<=576,"requests")
    timing=OUT/size/"screen-time.json"
    if not timing.exists():
        check(not readonly,"timing")
        z.put(timing,z.compact(dict(seconds=elapsed)))
    result=dict(model=meta,manifest=x.file_sha(LOCK),unique=len(unique),reused=dict(rt.used),
                disagree=sorted(k for k,d in unique.items() if d["program"]!=d["model"]),
                repeated=rt.hits["judge"],calls=rt.calls["judge"],seconds=rt.seconds["judge"],
                screening_seconds=read(timing)["seconds"],cohorts=summaries,
                sha256={p.name:x.file_sha(p) for p in sorted(dest.iterdir()) if p.name!="report.json"})
    check(len(result["sha256"])==8,"files")
    z.put(dest/"report.json",z.compact(result))
    print("VERIFIED",size,len(unique),rt.used,rt.calls,len(result["disagree"]),"fresh",rt.generated)


if __name__=="__main__":
    action,size=sys.argv[1:]
    check(action in ("freeze","check","run","audit") and size in CFG["reports"],"CLI")
    pairs,all_archives=zdata()
    prepared=setup(size)
    data,tie=make(pairs,action=="freeze")
    if action in ("freeze","check"):
        preflight(pairs,data,all_archives[size],prepared)
    else:
        run(pairs,data,tie,all_archives[size],prepared,action=="audit")

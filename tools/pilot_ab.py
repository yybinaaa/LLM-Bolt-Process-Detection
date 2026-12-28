"""Paired near/far installation and offline review priorities, with immutable inputs."""
import random
import sys
import time
from fractions import Fraction
from math import inf
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from tools import pilot_aa as aa

z,x,screen=aa.z,aa.x,aa.screen
read,check=aa.read,aa.check
CFG=read(ROOT/"configs/ab-v1.json")
LOCK=ROOT/"configs/ab-manifest.json"
OUT=ROOT/"runs/three_stage/ab-v1"
OLD=ROOT.parent/"LLM-Bolt-Process-Detection-AA/runs/three_stage/aa-v1"
DIST=("near","far")
KINDS=("good","bad")
GROUPS=CFG["scenarios"]


def layouts(source):
    rng=random.Random(CFG["layout"])
    result=[]
    for item in source:
        i=item["i"]
        table=item["table"]
        ranks=x.ranks(z.CELLS,table)
        batches={k:[j for j,b in enumerate(ranks,1) if b==k] for k in range(1,5)}
        correct=sorted(ranks)
        k=correct[i-1]
        s=correct.index(k+1)+8
        t=s+1
        def dist(a,b):
            return sum(abs(c-d) for c,d in zip(z.CELLS[a-1],z.CELLS[b-1]))
        triples=[(a,b,c) for a in batches[k] for b in batches[k+1] if dist(a,b)==1
                 for c in batches[k+1] if dist(a,c)>=4]
        check(triples and triples==sorted(triples) and correct[t-1]==k+1,"feasible triple")
        a,b,c=rng.choice(triples)
        reserved={i:a,s:b,t:c}
        for batch in batches.values():
            for h in reserved.values():
                if h in batch:
                    batch.remove(h)
            rng.shuffle(batch)
        by_batch={key:iter(v) for key,v in batches.items()}
        near=[reserved[n] if n in reserved else next(by_batch[rank]) for n,rank in enumerate(correct,1)]
        far=near.copy()
        far[s-1],far[t-1]=far[t-1],far[s-1]
        p=dict(id=item["id"],i=i,s=s,t=t,k=k,band=item["band"],rule=item["rule"],table=table,
               triple=[a,b,c],feasible=len(triples),distance=[dist(a,b),dist(a,c)])
        for name,good,first in (("near",near,b),("far",far,c)):
            bad=good.copy()
            bad[i-1],bad[s-1]=bad[s-1],bad[i-1]
            check(sorted(good)==list(range(1,65)) and bad[i-1]==first,"holes")
            p[name]=dict(good=good,bad=bad)
            check(z.verify([z.CELLS[q-1] for q in good],table,None) is None,"clear")
            j=z.verify([z.CELLS[q-1] for q in bad],table,i)
            check(j==item["j"]==p.setdefault("j",j),"earliest evidence")
        for kind in KINDS:
            u,v=p["near"][kind],p["far"][kind]
            check([n for n,(h,l) in enumerate(zip(u,v),1) if h!=l]==([s,t] if kind=="good" else [i,t]),"diff")
            check([ranks[q-1] for q in u]==[ranks[q-1] for q in v],"paired sequences")
        result.append(p)
    return result


def observe(pairs,g):
    rng=random.Random(int(g)) if g!="clean" else None
    data=[]
    for p in pairs:
        if rng is None:
            frames=[[list(map(z.cents,x.BOARD.coord_of(*rc)))] for rc in z.CELLS]
        else:
            frames=z.sample(rng)[1]["75"]
        points=[z.mean(f,len(f)) for f in frames]
        saved=None
        for dist in DIST:
            for kind in KINDS:
                order=p[dist][kind]
                match=z.match([points[h-1] for h in order])
                lookup=dict(zip(order,match["assigned"]))
                m=dict(assigned=[lookup[n] for n in range(1,65)] if lookup else [],
                       ambiguous=sorted(order[n-1] for n in match["ambiguous"]),duplicates=match["duplicates"])
                check(saved is None or saved==m,"geometry depends on order")
                saved=m
        if g=="clean":
            check(saved["assigned"]==z.CELLS,"clean round trip")
        data.append(dict(id=p["id"],frames=frames,points=points,match=saved))
    return data


def prepare(size,action):
    check(x.file_sha(aa.LOCK)==CFG["aa_manifest"],"AA manifest")
    check(z.CFG["sigma"]==CFG["sigma"] and CFG["rho"]==0.75 and CFG["frames"]==5,"noise")
    source,_=aa.zdata()
    aa.y.OUT=OUT/"dependency"
    _,_,meta,snap,ck,_,_=aa.y.setup(size)
    release=OLD/size/"public"
    check(x.file_sha(release/"report.json")==CFG["aa_reports"][size],"AA report")
    r=read(release/"report.json")
    check(r["model"]==meta==read(aa.OLD/size/"public/report.json")["model"] and
          r["manifest"]==CFG["aa_manifest"] and len(list((OLD/size/"cache/judge").glob("*.json")))==r["calls"],"AA weights")
    for f,h in r["sha256"].items():
        check(x.file_sha(release/f)==h,"AA file")
    pairs=layouts(source)
    data={g:observe(pairs,g) for g in GROUPS}
    stream=random.Random(CFG["tie_seed"])
    tie={}
    for g in GROUPS:
        tie[g]=list(range(96))
        stream.shuffle(tie[g])
    sums={}
    for name,content in dict(data,layouts=pairs).items():
        f=OUT/"shared"/(name+".json")
        z.put(f,z.compact(content))
        sums[f.name]=x.file_sha(f)
    manifest=dict(config=x.file_sha(ROOT/"configs/ab-v1.json"),shared=sums,tie=tie,aa=CFG["aa_manifest"])
    if action=="freeze":
        z.put(LOCK,z.compact(manifest))
    check(read(LOCK)==manifest,"AB freeze")
    print("manifest",x.file_sha(LOCK))
    rt=aa.runtime((meta,snap,ck),action!="run")
    rt.root=OUT/size/"cache"
    rt.old["AA"]=OLD/size/"cache/judge"
    return pairs,data,tie,rt,source


def events(pairs,data,g,dist):
    for p,d in zip(pairs,data[g]):
        check(p["id"]==d["id"],"pair identity")
        for kind in KINDS:
            idx=p[dist][kind]
            gold=[z.CELLS[i-1] for i in idx]
            xy=[d["points"][i-1] for i in idx]
            assigned=d["match"]["assigned"]
            cells=[assigned[i-1] for i in idx] if assigned else None
            yield dict(p,match={g:d["match"]}),kind,gold,xy,cells


def effect(d):
    if not d or d["before"][0]!="flag":
        return "ordinary"
    if d["after"][0]=="clear":
        return "cleared"
    return "delayed" if d["after"][1]>d["before"][1] else "ordinary"


def review(xy,cells,table):
    # No identifiers or labels. The same AA2 suggestion feeds both rankings.
    return screen.candidates(xy,cells,screen.grid(xy),table)[1]


def priority(status,d,method):
    if status!="ok":
        return (-1,0)
    group=int(method=="AB1" and effect(d)=="ordinary")
    return (group,Fraction(d["numerator"],d["denominator"]) if d else inf)


def preflight(pairs,data,tie,rt,source):
    screen.tests()
    # Replay all 192 original noisy AA2 choices on event-ordered observations.
    for name,fp in read(aa.LOCK)["shared"].items():
        f=OLD/"shared"/name
        check(x.file_sha(f)==fp,"AA observations")
        group=f.stem
        rows=read(OLD/rt.manifest["size"]/"public"/name)
        old={r["id"]:r for r in rows}
        for p,kind,g,gold,xy,cells in aa.events(source,{group:read(f)},group):
            if g.endswith("5"):
                check(z.compact(review(xy,cells,p["table"]))==z.compact(old[p["id"]+"-"+kind]["opts"][1]),"AA2 replay")
    # Suppression and delay have the same priority, never pick another pair.
    dummy=dict(before=("flag",3),after=("flag",4),numerator=2,denominator=1)
    assert priority("invalid",None,"AB1")<priority("ok",dummy,"AB1")<priority("ok",None,"AB1")
    assert priority("ok",dict(dummy,after=("clear",)),"AB1")==priority("ok",dummy,"AB1")
    assert priority("ok",dict(dummy,after=("flag",3)),"AB1")[0]==1
    assert priority("ok",dict(dummy,after=("flag",2)),"AB1")[0]==1
    keys=set()
    count=0
    for g in GROUPS:
        for dist in DIST:
            for p,kind,gold,xy,cells in events(pairs,data,g,dist):
                count+=1
                if cells:
                    prompt=x.main_prompt(x.ranks(cells,p["table"]))
                    key=x.cache_key(rt.manifest,"judge",prompt)
                    keys.add(key)
                    if any((d/(key+".json")).exists() for d in rt.old.values()):
                        rt.ask("judge",prompt)
                    if p["id"]=="z01" and kind=="bad":
                        d=review(xy,cells,p["table"])
                        opts=screen.candidates(xy,cells,screen.grid(xy),p["table"])
                        screen.validate(xy,cells,p["table"],opts)
                        check(d==opts[1],"candidate")
    check(count==576 and rt.generated==0,"requests")
    print("checked",count,len(keys),"reuse",rt.used,"new",len(keys)-len(rt.seen))

def diagnose(p,kind,gold,cells,d,rows):
    truth=screen.program(gold,p["table"])
    q=aa.diag(d,gold,cells,truth)
    deliberate=bool(d and kind=="bad" and (d["a"],d["b"])==(p["i"],p["s"]))
    local_ok=bool(deliberate and all(cells[n-1]==gold[n-1] for n in (p["i"],p["s"])))
    return dict(id=p["id"]+"-"+kind,option=d,effect=effect(d),truth=truth,
                intentional=deliberate,both_correct=local_ok,board_correct=bool(local_ok and gold==cells),
                **q,engines={e:dict(status=r["status"],error=r["error"],rank={}) for e,r in rows.items()})


def review_summary(records,e,tie):
    def wrong(r):
        return r["engines"][e]["error"]!="exact"
    def alarm(r):
        return not wrong(r) and r["truth"][0]=="flag"
    def useful(r):
        return wrong(r) and r["mutual"] and r["restores"]
    def tally(rows):
        return dict(total=len(rows),wrong=sum(map(wrong,rows)),correct=sum(not wrong(r) for r in rows),
                    correct_alarm=sum(map(alarm,rows)),useful=sum(map(useful,rows)),
                    false_alarm=sum(r["engines"][e]["error"]=="false_alarm" for r in rows),
                    delayed=sum(alarm(r) and r["effect"]=="delayed" for r in rows),
                    cleared=sum(alarm(r) and r["effect"]=="cleared" for r in rows),
                    both_correct=sum(r["both_correct"] for r in rows),
                    board_correct=sum(r["board_correct"] for r in rows),
                    intentional_correct=sum(r["both_correct"] and alarm(r) for r in rows))
    priority_set=[r for r in records if r["effect"]!="ordinary"]
    out=dict(baseline=tally(records),priority=tally(priority_set),changes={},
             absent=sum(not r["option"] for r in records),
             tied=sum(bool(r["option"] and r["option"]["ties"]>1) for r in records))
    for m in CFG["methods"]:
        scores=[priority(r["engines"][e]["status"],r["option"],m) for r in records]
        order=screen.order(scores,tie)
        for n,i in enumerate(order,1):
            records[i]["engines"][e]["rank"][m]=n
        out[m]={}
        for n in CFG["budgets"]:
            boundary=scores[order[n-1]]
            prior=tally([r for r,s in zip(records,scores) if s<boundary])
            tied=tally([r for r,s in zip(records,scores) if s==boundary])
            slots=n-prior["total"]
            expected={k:prior[k]+slots*tied[k]/tied["total"] for k in ("wrong","correct_alarm","useful")}
            out[m][str(n)]=dict(selected=tally([records[i] for i in order[:n]]),
                                remaining=tally([records[i] for i in order[n:]]),
                                boundary=[boundary[0],str(boundary[1])],slots=slots,tied=tied,expected=expected)
    for n in CFG["budgets"]:
        diff={}
        for name,test in (("all",lambda r:True),("wrong",wrong),("useful",useful),("correct_alarm",alarm)):
            a,b=[{r["id"] for r in records if r["engines"][e]["rank"][m]<=n and test(r)} for m in CFG["methods"]]
            diff[name]=dict(gain=sorted(b-a),loss=sorted(a-b))
        out["changes"][str(n)]=diff
    return out


def paired(near,far):
    def ids(rows):
        result={k:set() for k in ("strict","exact","first","pair","false_alarm","early")}
        strict={}
        for r in rows:
            pid=r["pair"]
            if r["strict"]:
                result["strict"].add(pid+"-"+r["kind"])
                if r["kind"]=="bad":
                    result["exact"].add(pid)
            if r["first"]:
                result["first"].add(pid)
            if r["error"] in ("false_alarm","early"):
                result[r["error"]].add(pid)
            strict[pid]=bool(strict.get(pid,True) and r["strict"])
        result["pair"]={k for k,v in strict.items() if v}
        return result
    a,b=ids(near),ids(far)
    return {k:dict(gain=sorted(a[k]-b[k]),loss=sorted(b[k]-a[k])) for k in a}


def run(pairs,data,tie,rt,source):
    size=rt.manifest["size"]
    dest=OUT/size/"public"
    unique={}
    cases={}
    diffs={}
    elapsed=0
    visible=0
    for g in GROUPS:
        pool={}
        for dist in DIST:
            key=g+"-"+dist
            records=[]
            detail=[]
            for p,kind,gold,xy,cells in events(pairs,data,g,dist):
                seq,preds=x.predict(cells,p["table"],rt.ask)
                if seq:
                    visible+=1
                    check(unique.setdefault(z.encode(seq),preds)==preds,"judge replay")
                rows={e:z.score(p,kind,g,gold,cells,seq,e,preds[e],preds["program"]) for e in ("model","program")}
                detail.extend(rows.values())
                start=time.monotonic()
                d=review(xy,cells,p["table"])
                elapsed+=time.monotonic()-start
                if d:
                    check(d["before"]==screen.answer(preds["program"],cells) and d["before"]!=d["after"],"AB0 option")
                records.append(diagnose(p,kind,gold,cells,d,rows))
            check(len(detail)==192 and len(records)==96,"denominators")
            cases[key]={}
            for e in ("model","program"):
                all_rows=[r for r in detail if r["engine"]==e]
                late=[r for r in all_rows if r["band"] in z.BANDS[2:]]
                pool[dist,e]=(all_rows,late)
                cases[key][e]=dict(all=z.summarize(all_rows,48),late=z.summarize(late,24),
                                   review=review_summary(records,e,tie[g]))
            aa.dump_csv(dest/(key+".csv"),detail)
            z.put(dest/(key+".json"),z.compact(records))
            print(key,cases[key]["model"]["review"]["baseline"])
        for e in ("model","program"):
            diffs[g+"-"+e]={label:paired(pool["near",e][i],pool["far",e][i]) for i,label in enumerate(("all","late"))}
    rt.unload()
    check(len(unique)==len(rt.seen)==sum(rt.used.values())+rt.calls["judge"],"cache counts")
    check(len(unique)+rt.hits["judge"]==visible<=576,"requests")
    timing=OUT/size/"review-time.json"
    if not timing.exists():
        check(not rt.readonly,"timing")
        z.put(timing,z.compact(dict(seconds=elapsed)))
    report=dict(model=rt.manifest,manifest=x.file_sha(LOCK),unique=len(unique),visible=visible,reused=dict(rt.used),
                disagree=sorted(k for k,d in unique.items() if d["program"]!=d["model"]),
                repeated=rt.hits["judge"],calls=rt.calls["judge"],seconds=rt.seconds["judge"],
                review_seconds=read(timing)["seconds"],cases=cases,near_vs_far=diffs,
                sha256={p.name:x.file_sha(p) for p in sorted(dest.iterdir()) if p.name!="report.json"})
    check(len(report["sha256"])==12,"files")
    z.put(dest/"report.json",z.compact(report))
    print("VERIFIED",size,len(unique),rt.used,rt.calls,len(report["disagree"]),"fresh",rt.generated)


if __name__=="__main__":
    action,size=sys.argv[1:]
    check(action in ("freeze","check","run","audit") and size in CFG["aa_reports"],"CLI")
    args=prepare(size,action)
    if action in ("freeze","check"):
        preflight(*args)
    else:
        run(*args)

"""AC: frozen AB1 review list, re-observe coordinates without editing verdicts."""
import csv
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from tools import pilot_ab as ab

aa,z,x=ab.aa,ab.z,ab.x
read,check=ab.read,ab.check
CFG=read(ROOT/"configs/ac-v1.json")
LOCK=ROOT/"configs/ac-manifest.json"
OUT=ROOT/"runs/three_stage/ac-v1"
OLD=ROOT.parent/"LLM-Bolt-Process-Detection-AB/runs/three_stage/ab-v1"
METHODS=tuple(CFG["methods"])
ENGINES=("model","program")
ALL=tuple(range(1,65))


def rounded(total):
    q,r=divmod(total,10)
    return q+int(r>5 or (r==5 and q%2==1))


def combine(original,new):
    check(len(original)==len(new)==5,"frame count")
    return [rounded(sum(axis)) for axis in zip(*(original+new))]


def replay_noise(seed,layouts,old):
    rng=random.Random(int(seed))
    other=random.Random(CFG["noise"][seed])
    streams={k:[] for k in ("B","AC1","AC2","AC3")}
    for p,record in zip(layouts,old):
        check(record["id"]==p["id"],"layout")
        batch={k:[] for k in streams}
        for h,rc in enumerate(z.CELLS):
            xy=x.BOARD.coord_of(*rc)
            first=[[rng.gauss(0,1) for _ in range(6)] for _ in range(2)]
            fresh=[[other.gauss(0,1) for _ in range(6)] for _ in range(2)]
            def frames(bias,draws):
                return [[z.cents(round(v+0.30*x.BOARD.spacing*(math.sqrt(0.75)*bias[a]+0.5*draws[a][t]),2))
                         for a,v in enumerate(xy)] for t in range(1,6)]
            bias=[v[0] for v in first]
            new_bias=[v[0] for v in fresh]
            batch["B"].append(bias)
            check(frames(bias,first)==record["frames"][h],"five-frame replay")
            check(z.mean(record["frames"][h],5)==record["points"][h],"five-frame mean")
            for m in ("AC1","AC2","AC3"):
                lam=CFG["methods"][m]
                b=[lam*v+math.sqrt(1-lam**2)*w for v,w in zip(bias,new_bias)]
                check(m!="AC1" or b==bias,"shared endpoint")
                check(m!="AC3" or b==new_bias,"independent endpoint")
                batch[m].append(frames(b,fresh))
        for k in streams:
            streams[k].append(dict(id=p["id"],values=batch[k]))
    return streams


def archive(size):
    folder=OLD/size/"public"
    check(x.file_sha(folder/"report.json")==CFG["ab_reports"][size],"AB release")
    report=read(folder/"report.json")
    check(report["manifest"]==CFG["ab_manifest"] and len(report["sha256"])==12,"AB config")
    for f,h in report["sha256"].items():
        check(x.file_sha(folder/f)==h,"AB score file")
    lists={}
    prior={}
    for seed in CFG["noise"]:
        for dist in ab.DIST:
            g=seed+"-"+dist
            candidates=read(folder/(g+".json"))
            ranks=[v["engines"]["model"]["rank"]["AB1"] for v in candidates]
            check(sorted(ranks)==list(range(1,97)),"ranking")
            selected={}
            for v,n in zip(candidates,ranks):
                if n<=24:
                    d=v["option"]
                    selected[v["id"]]=[d["a"],d["b"]] if d else []
            check(len(selected)==24,"budget")
            lists[g]=selected
            with (folder/(g+".csv")).open() as f:
                for r in csv.DictReader(f):
                    prior[g,r["pair"]+"-"+r["kind"],r["engine"]]=r
    check(len(prior)==768,"AB predictions")
    return lists,prior,report


def prepare(action,size):
    check(x.file_sha(ab.LOCK)==CFG["ab_manifest"],"AB manifest")
    check(CFG["methods"]==dict(AC0=None,AC1=1,AC2=.5,AC3=0,AC4=0),"lambda")
    check([rounded(i) for i in range(-400,401)]==[round(i/10) for i in range(-400,401)],"ties even")
    check(combine([[0,1]]*5,[[1,2]]*5)==[0,2],"raw cents")
    for f,h in read(ab.LOCK)["shared"].items():
        check(x.file_sha(OLD/"shared"/f)==h,"AB shared")
    layouts=read(OLD/"shared/layouts.json")
    check([p["id"] for p in layouts]==[f"z{i:02}" for i in range(1,49)],"pair IDs")
    for p,d in zip(layouts,read(OLD/"shared/clean.json")):
        check(p["id"]==d["id"],"clean ID")
        for dist in ab.DIST:
            for kind in ab.KINDS:
                order=p[dist][kind]
                check(z.match([d["points"][i-1] for i in order])["assigned"]==[z.CELLS[i-1] for i in order],"clean")
    indexed={s:archive(s) for s in CFG["ab_reports"]}
    lists,prior,report=indexed[size]
    aa.y.OUT=OUT/"dependency"
    _,_,meta,snap,ck,_,_=aa.y.setup(size)
    check(meta==report["model"]==read(ab.OLD/size/"public/report.json")["model"],"weights")
    check(len(list((OLD/size/"cache/judge").glob("*.json")))==report["calls"],"cache inventory")
    rt=aa.runtime((meta,snap,ck),action!="run")
    rt.root=OUT/size/"cache"
    rt.old.update(AA=ab.OLD/size/"cache/judge",AB=OLD/size/"cache/judge")
    sums={}
    data={}
    for seed in CFG["noise"]:
        d=read(OLD/"shared"/(seed+".json"))
        streams=replay_noise(seed,layouts,d)
        for k,values in streams.items():
            f=OUT/"shared"/(seed+"-"+k+".json")
            z.put(f,z.compact(values))
            sums[f.name]=x.file_sha(f)
        data[seed]=(d,streams)
    plans={s:z.sha(z.compact(v[0]).encode()) for s,v in indexed.items()}
    manifest=dict(ab=CFG["ab_manifest"],reports=CFG["ab_reports"],plans=plans,shared=sums,
                  identical=indexed["4b"][0]==indexed["1.7b"][0],config=x.file_sha(ROOT/"configs/ac-v1.json"))
    if action=="freeze":
        z.put(LOCK,z.compact(manifest))
    check(manifest==read(LOCK),"AC manifest")
    print("manifest",x.file_sha(LOCK),"same list and steps",manifest["identical"])
    return layouts,data,lists,prior,rt


def refit(points,first,extra,touched):
    # Arguments indexed only by event time. No physical IDs, rule or label.
    coords=list(points)
    for n in touched:
        coords[n-1]=combine(first[n-1],extra[n])
    check(all(coords[i-1]==points[i-1] for i in ALL if i not in touched),"changed outside budget")
    return z.match(coords)


def events(layouts,data,lists,seed,dist):
    group=seed+"-"+dist
    old,streams=data[seed]
    for idx,p in enumerate(layouts):
        d=old[idx]
        for kind in ab.KINDS:
            task=p["id"]+"-"+kind
            selected=task in lists[group]
            pair=tuple(lists[group].get(task,[]))
            check(not pair or (len(pair)==2 and 1<=pair[0]<pair[1]<=64),"AB1 steps")
            order=p[dist][kind]
            first=[d["frames"][n-1] for n in order]
            points=[d["points"][n-1] for n in order]
            orig=[tuple(d["match"]["assigned"][n-1]) for n in order]
            check(z.match(points)["assigned"]==orig,"AB event ordering")
            gold=[z.CELLS[n-1] for n in order]
            for m in METHODS:
                touched=ALL if m=="AC4" else (() if m=="AC0" else pair)
                if not touched:
                    cells=orig
                    meta=dict(duplicates=0,ambiguous=[])
                else:
                    src=streams["AC3" if m=="AC4" else m][idx]["values"]
                    extra={n:src[order[n-1]-1] for n in touched}
                    meta=refit(points,first,extra,touched)
                    cells=meta["assigned"] or None
                yield dict(p,match={m:meta}),kind,task,gold,orig,cells,m,selected,pair,touched


def previous(prior,group,task,cells,table):
    seq=x.ranks(cells,table)
    preds={}
    for e in ENGINES:
        r=prior[group,task,e]
        check(z.encode(seq)==r["seq_id"],"AB input")
        preds[e]=(r["status"],int(r["i"]) if r["i"] else None,int(r["j"]) if r["j"] else None)
    check(preds["program"]==("ok",*x.locate(seq)),"AB program")
    return seq,preds


def replay_check(row,prior):
    check(all(("" if v is None else str(v))==prior[k] for k,v in row.items() if k!="group"),"AB score")


def preflight(layouts,data,lists,prior,rt):
    keys=set()
    attempts=0
    for seed in data:
        for dist in ab.DIST:
            group=seed+"-"+dist
            costs=Counter()
            for p,kind,t,gold,orig,cells,m,selected,pair,steps in events(layouts,data,lists,seed,dist):
                costs[m]+=5*len(steps)
                if not steps:
                    check(cells==orig,"replay")
                    seq,preds=previous(prior,group,t,cells,p["table"])
                    for e in ENGINES:
                        row=z.score(p,kind,m,gold,cells,seq,e,preds[e],preds["program"])
                        replay_check(row,prior[group,t,e])
                elif cells:
                    attempts+=1
                    prompt=x.main_prompt(x.ranks(cells,p["table"]))
                    key=x.cache_key(rt.manifest,"judge",prompt)
                    keys.add(key)
                    if any((f/(key+".json")).exists() for f in rt.old.values()):
                        rt.ask("judge",prompt)
            check(costs["AC4"]==30720 and costs["AC0"]==0 and
                  all(costs[m]==10*sum(bool(v) for v in lists[group].values()) for m in METHODS[1:4]),"cost")
    check(rt.generated==0 and attempts<=672,"preflight calls")
    print("checked",attempts,"unique",len(keys),"reuse",rt.used,"expected",len(keys)-len(rt.seen))

def transitions(a,b):
    return dict(gain=sorted(t for t in a if not a[t]["strict"] and b[t]["strict"]),
                loss=sorted(t for t in a if a[t]["strict"] and not b[t]["strict"]))


def paired_metrics(rows,n):
    # AC1..3 can revisit only one member of a pair. Count geometry per record.
    good={r["pair"]:r for r in rows if r["kind"]=="good"}
    bad={r["pair"]:r for r in rows if r["kind"]=="bad"}
    check(len(rows)==2*n and good.keys()==bad.keys() and len(good)==n,"pair coverage")
    if rows[0]["group"] in ("AC0","AC4"):
        check(all(good[k]["cells"]==bad[k]["cells"] for k in good),"full shared geometry")
    errors=Counter(r["error"] for r in bad.values())
    check(sum(errors[k] for k in z.KINDS)==n,"failure classes")
    return dict(records=len(rows),cells=sum(r["cells"] for r in rows),
                boards=sum(r["cells"]==64 for r in rows),
                ambiguous=sum(r["ambiguous"] for r in rows),
                duplicates=sum(bool(r["duplicates"]) for r in rows),
                false_alarm=sum(r["error"]=="false_alarm" for r in good.values()),
                invalid_good=sum(r["error"]=="invalid" for r in good.values()),
                pairs=sum(good[k]["strict"]*bad[k]["strict"] for k in good),
                first=sum(r["first"] for r in bad.values()),
                **{key:errors[key] for key in z.KINDS})


def summary(rows,detail,e):
    parts={m:{r["pair"]+"-"+r["kind"]:r for r in rows if r["engine"]==e and r["group"]==m} for m in METHODS}
    base=parts["AC0"]
    out={}
    for m,part in parts.items():
        check(len(part)==96,"rows")
        block={r["task"]:r for r in detail if r["method"]==m}
        changes=transitions(base,part)
        gain,loss=map(len,(changes["gain"],changes["loss"]))
        alarms=[t for t,r in base.items() if r["strict"] and r["kind"]=="bad"]
        affected={t for t,r in block.items() if r["other_changes"]}
        cost=sum(b["cost"] for b in block.values())
        original={k:[] for k in ("unselected","missing","neither","still_wrong","recovered")}
        for t,r in base.items():
            if r["strict"]:
                continue
            q=block[t]
            k=("unselected" if not q["selected"] else "missing" if not q["candidate"] else
               "neither" if not q["candidate_mismatch"] else "recovered" if part[t]["strict"] else "still_wrong")
            original[k].append(t)
        categories={k:dict(ids=sorted(v),n=len(v),recovered=sum(part[t]["strict"] for t in v)) for k,v in original.items()}
        valid=sum(r["strict"] for r in part.values())
        check(valid==sum(r["strict"] for r in base.values())+gain-loss,"accounting")
        out[m]=dict(all=paired_metrics(list(part.values()),48),
                    late=paired_metrics([r for r in part.values() if r["band"] in z.BANDS[2:]],24),
                    strict=valid,gain=gain,loss=loss,net=gain-loss,changes=changes,
                    cost=cost,per_net=cost/(gain-loss) if gain>loss else None,
                    original=categories,alarm_outcomes=dict(Counter(part[t]["error"] for t in alarms)),
                    affected=dict(total=len(affected),gain=sorted(affected.intersection(changes["gain"])),
                                  loss=sorted(affected.intersection(changes["loss"]))),
                    no_candidate=sum(b["selected"] and not b["candidate"] for b in block.values()),
                    agreement=sum(r["agree"] for r in part.values()))
        if m in ("AC2","AC3"):
            out[m]["vs_AC1"]=transitions(parts["AC1"],part)
    return out


def codes(values):
    return " ".join(map(str,values))


def run(layouts,data,lists,prior,rt):
    size=rt.manifest["size"]
    root=OUT/size
    dest=root/"public"
    unique={}
    calls=0
    sections={}
    start=time.monotonic()
    for seed in data:
        for dist in ab.DIST:
            group=seed+"-"+dist
            rows=[]
            detail=[]
            for p,kind,t,gold,orig,cells,m,selected,pair,steps in events(layouts,data,lists,seed,dist):
                if steps:
                    seq,preds=x.predict(cells,p["table"],rt.ask)
                    if seq:
                        calls+=1
                        check(unique.setdefault(z.encode(seq),preds)==preds,"repeated sequence")
                else:
                    seq,preds=previous(prior,group,t,orig,p["table"])
                for e in ENGINES:
                    row=z.score(p,kind,m,gold,cells,seq,e,preds[e],preds["program"])
                    if not steps:
                        replay_check(row,prior[group,t,e])
                    rows.append(row)
                changed=[n for n in ALL if cells and cells[n-1]!=orig[n-1]]
                detail.append(dict(task=t,method=m,selected=int(selected),candidate=codes(pair),
                                   candidate_mismatch=int(any(orig[n-1]!=gold[n-1] for n in pair)),
                                   touched=codes(steps),cost=5*len(steps),changed=codes(changed),
                                   other_changes=codes([n for n in changed if n not in steps]),
                                   assigned=codes([10*r+c for r,c in (cells or [])]),
                                   ambiguous=codes(p["match"][m]["ambiguous"]),duplicates=p["match"][m]["duplicates"]))
            check(len(rows)==960 and len(detail)==480,"coverage")
            sections[group]={e:summary(rows,detail,e) for e in ENGINES}
            aa.dump_csv(dest/(group+".csv"),rows)
            aa.dump_csv(dest/(group+"-match.csv"),detail)
            print(group,[sections[group]["model"][m]["strict"] for m in METHODS])
    rt.unload()
    check(len(unique)==len(rt.seen)==sum(rt.used.values())+rt.calls["judge"],"cache")
    check(len(unique)+rt.hits["judge"]==calls<=672,"requests")
    timing=root/"elapsed.json"
    if not timing.exists():
        check(not rt.readonly,"no elapsed time")
        z.put(timing,z.compact(dict(seconds=time.monotonic()-start)))
    report=dict(model=rt.manifest,manifest=x.file_sha(LOCK),unique=len(unique),requests=calls,reused=dict(rt.used),
                disagree=sorted(k for k,d in unique.items() if d["program"]!=d["model"]),
                repeated=rt.hits["judge"],calls=rt.calls["judge"],seconds=rt.seconds["judge"],
                elapsed=read(timing)["seconds"],sections=sections,
                sha256={p.name:x.file_sha(p) for p in sorted(dest.iterdir()) if p.name!="report.json"})
    check(len(report["sha256"])==8,"public inventory")
    z.put(dest/"report.json",z.compact(report))
    print("VERIFIED",size,len(unique),rt.used,rt.calls,len(report["disagree"]),"fresh",rt.generated)


if __name__=="__main__":
    action,size=sys.argv[1:]
    check(action in ("freeze","check","run","audit") and size in CFG["ab_reports"],"arguments")
    args=prepare(action,size)
    if action in ("freeze","check"):
        preflight(*args)
    else:
        run(*args)

"""X: paired coordinates, natural-language rule tables and frozen time judges."""
import argparse
import csv
import gc
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from boltcheck.rectgrid import Layout, first_inversion, grid_from_rc_events
from boltcheck.stages.cases import datasets, truth
from boltcheck.stages.protocol import TEXT, LIMITS, PROMPT_VERSION, zone_prompt, parse, compact
from boltcheck.stages.tuv_protocol import VERSION, main_prompt, parse_final
from boltcheck.stages.runner import save, digest
from tools.tuv_eval import adapter_hashes, verify_checkpoint, immutable_json, read_json, MODELS
from tools.tuv_fit import read_rows
from boltcheck.inference import Perf, generate, load_model, load_tokenizer

CFG = read_json(ROOT/"configs/x-v1.json")
OUT = ROOT/"runs/three_stage/x-v1"
TUV = Path(os.getenv("TUV_RUN", ROOT.parent/"LLM-Bolt-Process-Detection-TUV/runs/three_stage/tuv-v1"))
W = Path(os.getenv("W_RUN", ROOT.parent/"LLM-Bolt-Process-Detection-W/runs/three_stage/w-v1"))
BOARD = Layout(8,8)
LEVELS = CFG["levels"]
GROUPS = ("X0","X1","X2","X3","X4")


def check(condition, why):
    if not condition:
        raise ValueError(why)


def file_sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def by_step(grid):
    return [(r,c) for _,r,c in sorted((k,r,c) for r,row in enumerate(grid,1)
                                     for c,k in enumerate(row,1))]


def ranks(cells, table):
    return [table[r-1][c-1] for r,c in cells]


def locate(seq):
    p = first_inversion(seq)
    return (p[0]+1,p[1]+1) if p is not None else (None,None)


def geometry(coords):
    if len(coords)!=64:
        return None,"count"
    cells = [[0,0] for _ in coords]
    for axis in (0,1):
        order = sorted(range(64),key=lambda k: coords[k][axis])
        for n,k in enumerate(order):
            if n and not n%8 and coords[k][axis]==coords[order[n-1]][axis]:
                return None,"tie"
            cells[k][1-axis] = 1+n//8
    cells = list(map(tuple,cells))
    if sorted(cells)!=BOARD.all_rc():
        return None,"collision"
    return cells,"ok"


def restore_prompt(coords):
    body = "\n".join(f"{k}: ({x:.2f},{y:.2f})" for k,(x,y) in enumerate(coords,1))
    return ("钢板为8行8列规则阵列，横坐标向右增大，纵坐标向下增大。每孔只记录一次。"
            "以下为步号和观测坐标 (x,y)。\n"+body+
            "\n从上到下、从左到右填写各孔的操作步号，1到64各一次。"
            "只输出 JSON，字段 rows、cols 为整数，grid 为逐行的二维整数数组。")


def table_answer(out, task):
    if out["finish_reason"] != "stop":
        return None,"truncated" if out["finish_reason"]=="length" else "generation_error"
    try:
        grid = parse(out["text"],task,BOARD.name)
    except (ValueError,RecursionError):
        return None,"invalid"
    if len(grid)!=8 or any(len(row)!=8 for row in grid):
        return None,"shape"
    if task=="zone" and any(not 1<=v<=4 for row in grid for v in row):
        return None,"range"
    return (by_step(grid) if task=="restore" else grid),"ok"


def build():
    test = datasets()["test"]
    boards = [b for b in test["cases"] if b["shape"]==BOARD.name]
    rng = random.Random(CFG["seed"])
    rules, visible = {}, []
    for b in boards:
        cells = by_step(b["grid"])
        check(geometry(b["coords"])==(cells,"ok"),"clean geometry")
        check([BOARD.coord_of(*p) for p in cells]==list(map(tuple,b["coords"])),"direction")
        noise = [[rng.gauss(0,1) for _ in range(2)] for _ in cells]
        b["xy"] = {str(level): [[round(v+eps*BOARD.spacing*level/100,2)
                               for v,eps in zip(xy,e)] for xy,e in zip(b["coords"],noise)]
                   for level in LEVELS}
        for q in b["tasks"]:
            z = test["zones"][q["zone"]]
            text = TEXT[z["rule"]]["test"][z["wording"]]
            rules[q["zone"]] = dict(text=text,table=z["grid"])
            seq = ranks(cells,z["grid"])
            visible.append(tuple(seq))
            scan = next(((i+1,j+1) for i in range(64) for j in range(i+1,64)
                         if seq[i]>seq[j]), (None,None))
            exp = q["expected"]
            check(truth(b["grid"],z["grid"])==exp,"project label")
            check(scan==locate(seq)==(exp["first_step"],exp["evidence_step"]),"double scan")
            check((list(cells[scan[0]-1]) if scan[0] else None)==exp["first_rc"],"rc")
        check(sum(q["expected"]["first_step"] is not None for q in b["tasks"])==1,"pair")
    check(len(boards)==24 and len(visible)==48 and len(rules)==12,"input count")
    check(len({zone_prompt(BOARD.name,z["text"]) for z in rules.values()})==12,"rule prompts")
    return boards,rules,visible


def overlap(visible):
    refs = {k:read_rows(TUV/"data",k+".jsonl",v) for k,v in CFG["tuv"].items()}
    refs["W"] = read_rows(W,"pairs.jsonl",CFG["w"])
    sets = {k:{tuple(r["sequence"]) for r in group} for k,group in refs.items()}
    sets["any"] = set().union(*sets.values())
    out = {}
    for label,seqs in [("all",visible),("compliant",[s for s in visible if not locate(s)[0]]),
                       ("violating",[s for s in visible if locate(s)[0]])]:
        out[label]=dict(tasks=len(seqs),unique=len(set(seqs)),
            matches={k:dict(tasks=sum(s in ref for s in seqs), unique=len(set(seqs)&ref))
                     for k,ref in sets.items()})
    return out


def prepare(size):
    from huggingface_hub import snapshot_download
    check([PROMPT_VERSION,VERSION]==CFG["versions"] and LIMITS==CFG["limits"],"protocol")
    check(read_json(ROOT/"configs/tuv-v1.json")["max_new_tokens"]==LIMITS["judge"],"decode")
    boards,rules,visible = build()
    inputs = OUT/"inputs.json"
    immutable_json(inputs,dict(boards=boards,rules=rules))
    audit = dict(config=CFG,inputs_sha256=file_sha(inputs),overlap=overlap(visible),
                 boards=len(boards),coord_sets=72,paired_tasks=144,zone_prompts=12)
    immutable_json(OUT/"audit.json",audit)
    group,step,sha,snapshot_id = CFG["models"][size]
    snap = Path(snapshot_download(MODELS[size], local_files_only=True))
    check(snap.name==snapshot_id,"snapshot")
    sel = read_json(TUV/"selection"/size/(group+".json"))
    path = TUV/"fit"/size/group/sel["adapter"]
    check(sel["selected_step"]==step==verify_checkpoint(path)["global_step"],"checkpoint")
    weights = adapter_hashes(path)
    check(sel["adapter_sha256"]==weights and weights["adapter_model.safetensors"]==sha,"weights")
    manifest = dict(size=size,group=group,step=step,snapshot=snap.name,weights=weights,
                    tokenizer={k:file_sha(snap/k) for k in ("tokenizer.json","tokenizer_config.json")},
                    base_weights={f.name:file_sha(f) for f in sorted(snap.glob("*.safetensors"))},
                    thinking=False,sample=False,precision="nf4-bf16-double",audit_sha256=file_sha(OUT/"audit.json"))
    check(manifest["base_weights"],"base weights missing")
    immutable_json(OUT/size/"manifest.json",manifest)
    print(size,group,step,audit["inputs_sha256"],audit["overlap"],flush=True)
    return boards,rules,snap,path,manifest,audit


def cache_key(manifest,task,prompt):
    return digest([manifest,task,prompt,LIMITS[task],VERSION if task=="judge" else PROMPT_VERSION])


class Runtime:
    def __init__(self,manifest,snap,adapter,readonly):
        self.manifest,self.snap,self.adapter = manifest,snap,adapter
        self.root = OUT/manifest["size"]/"cache"
        self.readonly = readonly
        self.model = self.tok = self.role = None
        self.seen = {}
        self.calls,self.hits,self.seconds,self.tokens = (Counter() for _ in range(4))
        self.generated = 0

    def unload(self):
        self.model = self.tok = self.role = None
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()

    def ask(self,task,prompt):
        key = cache_key(self.manifest,task,prompt)
        if key in self.seen:
            self.hits[task]+=1
            return self.seen[key]
        path = self.root/task/(key+".json")
        if not path.exists():
            check(not self.readonly,"missing cache in audit")
            role = "adapter" if task=="judge" else "base"
            if self.role!=role:
                self.unload()
                self.tok = load_tokenizer(self.snap,offline=True)
                self.model = load_model(self.snap,self.adapter if role=="adapter" else None,offline=True)
                self.role = role
            out = generate(self.model,self.tok,prompt,LIMITS[task],Perf())
            save(path,compact(dict(key=key,output=out,sha256=digest([key,out])))+"\n",immutable=True)
            self.generated+=1
        rec=read_json(path)
        out=rec["output"]
        check(rec["key"]==key and digest([key,out])==rec["sha256"],"cache integrity")
        self.seen[key]=out
        self.calls[task]+=1
        self.seconds[task]+=out["latency_s"]
        self.tokens[task]+=out["completion_tokens"]
        if self.calls[task]%5==0:
            print(task,self.calls[task],round(self.seconds[task],1),"s",flush=True)
        return out

def predict(cells,table,ask):
    if cells is None or table is None:
        return None,{"program":("blocked",None,None),"model":("blocked",None,None)}
    seq = ranks(cells,table)
    parsed = parse_final(ask("judge",main_prompt(seq)))
    p = parsed["prediction"] or {}
    return seq,{"program":("ok",*locate(seq)),
                "model":(parsed["status"],p.get("first_step"),p.get("evidence_step"))}


def score(b,q,level,group,cells,table,truth_table,order_state,zone_state,seq,engine,pred):
    status,i,j = pred
    good = status=="ok"
    exp=q["expected"]
    a,h=exp["first_step"],exp["evidence_step"]
    rc = list(cells[i-1]) if i else [None,None]
    expected_rc = exp["first_rc"] or [None,None]
    xy=b["xy"][str(level)]
    base=by_step(b["grid"])
    seq_ok=seq==ranks(base,truth_table)
    first=good and a is not None and i==a
    joint=first and j==h
    full=joint and rc==expected_rc
    strict=full if a else good and i is None
    upstream=cells==base and table==truth_table
    return dict(board=b["id"],task=q["id"],zone=q["zone"],noise=level,group=group,engine=engine,
                order_state=order_state,zone_state=zone_state,order_ok=cells==base,zone_ok=table==truth_table,
                cell_hits=sum(x==y for x,y in zip(cells or [],base)),seq_ok=seq_ok,status=status,
                expected_i=a,expected_j=h,expected_r=expected_rc[0],expected_c=expected_rc[1],
                i=i,j=j,r=rc[0],c=rc[1],obs_x=xy[i-1][0] if i else None,obs_y=xy[i-1][1] if i else None,
                first=first,joint=joint,full=full,strict=strict,false_alarm=good and not a and i is not None,
                missed=good and a is not None and i is None,rc_only=joint and not full,
                lucky=not upstream and strict,blocked=status=="blocked",
                judge_invalid=status not in ("ok","blocked"))


def aggregate(rows):
    keys=("first","joint","full","false_alarm","missed","blocked","judge_invalid","seq_ok","rc_only","lucky")
    summary={k:sum(r[k] for r in rows) for k in keys}
    check(len(rows)==48 and sum(bool(r["expected_i"]) for r in rows)==24,"denominator")
    boards={r["board"]:r for r in rows}
    check(len(boards)==24,"boards")
    summary.update(boards_ok=sum(r["order_ok"] for r in boards.values()),
                   cells_ok=sum(r["cell_hits"] for r in boards.values()),
                   order_states=dict(Counter(r["order_state"] for r in boards.values())),
                   zone_invalid_tasks=sum(r["zone_state"]!="ok" for r in rows),
                   pairs=sum(all(x["strict"] for x in rows if x["board"]==k) for k in boards),
                   invalid=sum(r["status"]!="ok" for r in rows))
    return summary


def changes(before,after):
    def index(rows):
        task={r["task"]:r["strict"] for r in rows}
        full={r["board"]:r["full"] for r in rows if r["expected_i"]}
        pair={r["board"]:all(x["strict"] for x in rows if x["board"]==r["board"]) for r in rows}
        return {"task":task,"full":full,"pair":pair}
    a,b=index(before),index(after)
    out={}
    for k in a:
        check(a[k].keys()==b[k].keys(),"alignment")
        out[k]=dict(gain=[t for t in a[k] if b[k][t] and not a[k][t]],
                    loss=[t for t in a[k] if a[k][t] and not b[k][t]])
    return out


def run(size,prepared,readonly):
    boards,rules,snap,path,manifest,audit=prepared
    rt=Runtime(manifest,snap,path,readonly)
    learned={}
    for name,z in rules.items():
        learned[name]=table_answer(rt.ask("zone",zone_prompt(BOARD.name,z["text"])),"zone")
    restored={}
    for b in boards:
        for level in LEVELS:
            p=restore_prompt(b["xy"][str(level)])
            restored[b["id"],level]=table_answer(rt.ask("restore",p),"restore")
    rt.unload()
    details=[]
    for b in boards:
        original=(by_step(b["grid"]),"ok")
        for q in b["tasks"]:
            gold=rules[q["zone"]]["table"]
            shared={}
            for level in LEVELS:
                for group in GROUPS:
                    cells,os1 = (geometry(b["xy"][str(level)]) if group=="X1" else
                                 restored[b["id"],level] if group in ("X2","X4") else original)
                    table,zs = learned[q["zone"]] if group in ("X3","X4") else (gold,"ok")
                    if group in ("X0","X3"):
                        if group not in shared:
                            shared[group]=predict(cells,table,rt.ask)
                        seq,preds=shared[group]
                    else:
                        seq,preds=predict(cells,table,rt.ask)
                    for engine,pred in preds.items():
                        details.append(score(b,q,level,group,cells,table,gold,os1,zs,seq,engine,pred))
    rt.unload()
    check(len(details)==1440 and len({(r["task"],r["noise"],r["group"],r["engine"]) for r in details})==1440,"rows")
    zones={k:dict(state=v[1],exact=v[0]==rules[k]["table"]) for k,v in learned.items()}
    report=dict(manifest=manifest,audit=audit,zones=zones,zone_exact=sum(r["exact"] for r in zones.values()),
                calls=dict(rt.calls),cache_hits=dict(rt.hits),seconds=dict(rt.seconds),tokens=dict(rt.tokens),
                shared_noise_references=192,results={},paired={})
    check(rt.calls["restore"]==72 and rt.calls["zone"]==12,"base calls")
    check(rt.calls["judge"]+rt.hits["judge"]==sum(
        r["engine"]=="model" and not r["blocked"] and (r["noise"]==0 or r["group"] not in ("X0","X3"))
        for r in details),"cache ledger")
    for level in LEVELS:
        for engine in ("program","model"):
            key=f"{level}-{engine}"
            groups={g:[r for r in details if r["noise"]==level and r["group"]==g and r["engine"]==engine]
                    for g in GROUPS}
            report["results"][key]={g:aggregate(rows) for g,rows in groups.items()}
            report["paired"][key]={g+"-vs-"+base:changes(groups[base],groups[g])
                                     for g,base in [("X1","X0"),("X2","X0"),("X4","X2"),("X4","X3")]}
            if engine=="program":
                check(report["results"][key]["X0"]["pairs"]==24,"oracle")
                if level==0:
                    check(report["results"][key]["X1"]["pairs"]==24,"clean geometry")
    dest=OUT/size/"public"
    for level in LEVELS:
        for engine in ("program","model"):
            f=io.StringIO()
            writer=csv.DictWriter(f,list(details[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(r for r in details if r["noise"]==level and r["engine"]==engine)
            save(dest/f"{level}-{engine}.csv",f.getvalue(),immutable=True)
    report["csv_sha256"]={p.name:file_sha(p) for p in sorted(dest.glob("*.csv"))}
    immutable_json(dest/"report.json",report)
    print("OK",size,"calls",report["calls"],"hits",report["cache_hits"],"fresh",rt.generated)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("check","run","audit"))
    p.add_argument("size",choices=tuple(CFG["models"]))
    a=p.parse_args()
    prepared=prepare(a.size)
    if a.action!="check":
        run(a.size,prepared,a.action=="audit")


if __name__=="__main__":
    main()

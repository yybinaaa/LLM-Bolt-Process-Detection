"""W preference pilot on the audited direct-answer T checkpoint from #41."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"src")]
from tools.tuv_fit import Encoding, immutable_json, read_json, read_rows, load_tokenizer, nf4_config, MODELS
from tools.tuv_eval import adapter_hashes, evaluate, best_checkpoint, verify_checkpoint, summarize, score_row
from boltcheck.stages.runner import digest, save
from boltcheck.stages.tuv_data import encode_jsonl
from boltcheck.stages.tuv_protocol import main_prompt, parse_final, VERSION
from boltcheck.stages.tuv_checkpoint import CachedFlops, prepare_resume, seal_checkpoint
from boltcheck.stages.w_pairs import build, require, check_pair

OLD = Path(os.environ.get("TUV_RUN", ROOT.parent/"LLM-Bolt-Process-Detection-TUV/runs/three_stage/tuv-v1"))
DATA = OLD/"data"
OUT = ROOT/"runs/three_stage/w-v1"
CFG = read_json(ROOT/"configs/w-v1.json")
BASE = read_json(ROOT/"configs/tuv-v1.json")
SPLITS = ("test", "opq")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def frozen(split):
    return read_rows(DATA, split+".jsonl", CFG["ledger"][split])


def start(size):
    opts = {}
    for g in "tuv":
        sel = read_json(OLD/"selection"/size/(g+".json"))
        scores = {int(n): v for n, v in sel["validation"].items()}
        n = best_checkpoint(scores)
        require(n == sel["selected_step"], "selection")
        s = scores[n]
        opts[g] = ((-s["first_ok"], s["false_alarm"], -s["joint_ok"]), sel)
    g = min(opts, key=lambda k: opts[k][0])
    sel = opts[g][1]
    path = OLD/"fit"/size/g/sel["adapter"]
    verify_checkpoint(path)
    hashes = adapter_hashes(path)
    require(g == "t" and hashes == sel["adapter_sha256"] and
            hashes["adapter_model.safetensors"] == CFG["w0"][size], "unexpected W0")
    return path


def replay(size, snapshot, adapter):
    archive = read_json(OLD/"release"/size/"metrics.json")
    require(archive["ledger_sha256"] == CFG["ledger"], "ledger")
    for split in SPLITS:
        src = OLD/"eval"/size/"t"/split
        dst = OUT/"eval"/size/"w0"/split
        summary = read_json(src/"summary.json")
        control = summary["control"]
        require(control == dict(size=size, snapshot=snapshot.name, setting="t", split=split,
                adapter=adapter.name, adapter_sha256=adapter_hashes(adapter),
                data_sha256=CFG["ledger"][split], prompt_version=VERSION, thinking=False,
                do_sample=False, max_new_tokens=BASE["max_new_tokens"], precision="nf4-bf16-double"), "W0")
        rows = []
        for item in frozen(split):
            data = read_json(src/"raw"/(item["id"]+".json"))
            checksum = data.pop("sha256")
            parsed = parse_final(data["output"])
            require(data["id"] == item["id"] and data["prompt"] == main_prompt(item["sequence"])
                    and checksum == digest(data) and data["parse"] == parsed, "replay")
            rows.append(dict(score_row(item, parsed, data["output"], "t"), size=size))
        require(summary == dict(control=control, **summarize(rows)), "summary")
        for file in ("details.jsonl", "summary.json"):
            require(sha(src/file) == archive["archive_inventory"][split][str((src/file).relative_to(OLD))],
                    "W0 archive")
        require(encode_jsonl(rows).encode() == (src/"details.jsonl").read_bytes(), "W0 details")
        save(dst/"details.jsonl", encode_jsonl(rows), immutable=True)
        immutable_json(dst/"summary.json", summary)
        print("W0 replay", size, split, len(rows), sha(src/"details.jsonl"))


def prepare():
    require(read_json(OLD/"report.json")["complete"], "incomplete #41")
    require(read_json(DATA/"manifest.json")["sha256"] == CFG["ledger"], "ledger")
    held = [r for split in CFG["ledger"] for r in frozen(split)]
    pairs, stats = build(held, CFG["seed"])
    path = OUT/"pairs.jsonl"
    save(path, encode_jsonl(pairs), immutable=True)
    stats.update(sha256=sha(path), ledger=CFG["ledger"])
    immutable_json(OUT/"audit.json", stats)
    print("pairs", stats["kinds"], stats["sha256"], "positions", len(stats["first"]))


def features(size, snap, w0):
    tok = load_tokenizer(snap, offline=True)
    tok.padding_side = "right"
    enc = Encoding(tok, BASE)
    audit = read_json(OUT/"audit.json")
    pairs = read_rows(OUT, "pairs.jsonl", audit["sha256"])
    require(len(pairs) == CFG["pairs"] == 1600, "pairs")
    packed = []
    for r in pairs:
        check_pair(r)
        prompt = main_prompt(r["sequence"])
        pair = []
        for side in ("chosen","rejected"):
            row = dict(id=r["id"], prompt=prompt, response=r[side])
            prefix, target = enc.ids(row)
            feat = enc.features(row)
            require(feat["labels"] == [-100]*len(prefix)+target and target[-1] == tok.eos_token_id,
                    "prompt/EOS loss mask")
            pair.append(feat)
        packed.append(pair)
    meta = dict(size=size, snapshot=snap.name, w0=adapter_hashes(w0), config=CFG, base=BASE,
                prompt=VERSION, tokenizer={k:sha(snap/k) for k in ("tokenizer.json","tokenizer_config.json")},
                pairs=audit["sha256"], encodings_sha256=digest(packed),
                max_length=max(len(f["labels"]) for pair in packed for f in pair), truncated=0)
    immutable_json(OUT/"tokens"/(size+".json"), meta)
    return packed, tok, meta


def batch(rows, pad):
    import torch
    length = max(len(r["labels"]) for r in rows)
    out = {k: torch.tensor([r[k]+[v]*(length-len(r[k])) for r in rows], dtype=torch.long)
           for k,v in (("input_ids",pad), ("attention_mask",0), ("labels",-100))}
    require(not ((out["attention_mask"] == 0) & (out["labels"] != -100)).any(), "padding loss")
    return out


def logps(model, inputs):
    import torch
    targets = inputs["labels"][:, 1:]
    mask = targets != -100
    # Restrict the vocabulary projection to the tail containing all supervised positions.
    keep = targets.shape[1] - int(mask.any(dim=0).nonzero()[0].item()) + 1
    logits = model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                   use_cache=False, logits_to_keep=keep).logits[:, :-1].float()
    y = targets[:, -(keep-1):]
    ce = torch.nn.functional.cross_entropy(logits.flatten(0,1), y.reshape(-1), reduction="none")
    return -ce.view_as(y).sum(dim=1)


def dpo(delta, ref):
    import torch
    return -torch.nn.functional.logsigmoid(CFG["beta"]*((delta[0]-delta[1])-(ref[0]-ref[1])))


def load(snap, path, train):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel, prepare_model_for_kbit_training
    model = AutoModelForCausalLM.from_pretrained(str(snap), quantization_config=nf4_config(),
            device_map={"":0}, dtype=torch.bfloat16, local_files_only=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=train)
    model = PeftModel.from_pretrained(model, str(path), is_trainable=train, local_files_only=True)
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    require(any(p.requires_grad for p in model.parameters()) == train, "frozen reference")
    return model.eval()


def infer(model, pair, pad):
    import torch
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = logps(model, {k:v.cuda() for k,v in batch(pair,pad).items()})
        require(torch.isfinite(result).all().item(), "reference logp")
        return result.tolist()


def reference(snap, w0, packed, pad, meta, root):
    import torch
    base = root/"reference"/meta["size"]
    immutable_json(base/"manifest.json", dict(meta=meta, count=len(packed)))
    model = None
    started = time.monotonic()
    refs = []
    for n, pair in enumerate(packed):
        path = base/f"{n:04d}.json"
        if not path.exists():
            if model is None:
                model = load(snap, w0, False)
            ref = infer(model, pair, pad)
            immutable_json(path, dict(logps=ref, checksum=digest([pair, ref])))
        row = read_json(path)
        require(row["checksum"] == digest([pair, row["logps"]]), "reference mismatch")
        refs.append(row["logps"])
        if (n+1) % 100 == 0:
            print("W0 reference", n+1)
    require(adapter_hashes(w0) == meta["w0"], "W0 changed")
    summary = base/"summary.json"
    if not summary.exists():
        immutable_json(summary, dict(seconds=time.monotonic()-started, peak_mib=torch.cuda.max_memory_allocated()/2**20,
                       records=len(refs), checksum=digest(refs)))
    require(digest(refs) == read_json(summary)["checksum"], "reference cache")
    return refs


def train(size, group, snap, w0, packed, pad, meta, root, smoke, stop):
    import torch
    from transformers import Trainer, TrainingArguments, TrainerCallback, set_seed
    from datasets import Dataset
    import gc
    torch.cuda.reset_peak_memory_stats()
    packed = packed[:16] if smoke else packed
    dest = root/"fit"/size/group
    per = 1 if smoke else CFG["save_steps"]
    steps = len(packed)//8
    require(CFG["effective_batch"] == 8 and CFG["epochs"] == 1 and steps == 2*per, "budget")
    immutable_json(dest/"manifest.json", dict(meta=meta, steps=steps, group=group, every=per))
    resume = prepare_resume(dest, True)
    if (dest/"summary.json").exists():
        require(all(verify_checkpoint(dest/f"checkpoint-{s}") for s in (per,steps)), "resume")
        return
    started = time.monotonic()
    refs = reference(snap, w0, packed, pad, meta, root) if group == "w2" else [[0.,0.]]*len(packed)
    gc.collect()
    torch.cuda.empty_cache()
    set_seed(CFG["seed"])
    model = load(snap, w0, True)
    if group == "w2":
        for i in (0,len(packed)//2,len(packed)-1):
            diff = max(abs(a-b) for a,b in zip(infer(model, packed[i], pad), refs[i]))
            print("initial policy/reference logp abs delta", i, diff)
            require(diff <= 1e-4, "initial policy vs frozen reference")
    model.train()
    records = [dict(features=pair if group == "w2" else pair[:1], ref=ref, idx=i)
               for i,(pair,ref) in enumerate(zip(packed,refs,strict=True))]
    dataset = Dataset.from_list(records)

    def collate(rows):
        require(len(rows)==1, "microbatch")
        return dict(**batch(rows[0]["features"],pad), ref=torch.tensor(rows[0]["ref"]),
                    idx=torch.tensor(rows[0]["idx"]))

    class Pilot(CachedFlops, Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            require(not return_outputs, "train only")
            idx = int(inputs.pop("idx").item())
            ref = inputs.pop("ref")
            order.append(idx)
            values = logps(model, inputs)
            loss = dpo(values,ref) if group=="w2" else -values[0]/(inputs["labels"]!=-100).sum()
            require(torch.isfinite(loss).item(), "nonfinite loss")
            return loss

    class Check(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            path = dest/f"checkpoint-{state.global_step}"
            require(len(order)==8*state.global_step, "sample count")
            immutable_json(path/"order.json", order)
            seal_checkpoint(path, state.global_step)
            if stop and state.global_step == 1:
                control.should_training_stop = True

    order = read_json(resume/"order.json") if resume else []
    args = TrainingArguments(output_dir=str(dest), per_device_train_batch_size=1,
            gradient_accumulation_steps=8, num_train_epochs=1, learning_rate=CFG["learning_rate"],
            lr_scheduler_type=BASE["scheduler"], warmup_steps=0 if smoke else BASE["warmup_steps"],
            logging_steps=1 if smoke else 10, save_strategy="steps", save_steps=per,
            eval_strategy="no", bf16=True, gradient_checkpointing=True, optim=BASE["optimizer"],
            report_to=[], remove_unused_columns=False, seed=CFG["seed"], data_seed=CFG["seed"],
            disable_tqdm=True)
    trainer = Pilot(model=model, args=args, train_dataset=dataset, callbacks=[Check()], data_collator=collate)
    trainer.model_accepts_loss_kwargs = False
    trainer.cache_flops_model()
    if not resume or len(order) != len(records):
        trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        if stop and trainer.state.global_step == 1:
            verify_checkpoint(dest/"checkpoint-1")
            print("smoke checkpoint ready for restart")
            return
        require(trainer.state.global_step==steps, "steps")
    require(sorted(order)==list(range(len(records))), "epoch order")
    immutable_json(root/size/"shared-order.json",order)
    for n in (per,steps):
        verify_checkpoint(dest/f"checkpoint-{n}")
    require(meta["w0"]==adapter_hashes(w0), "W0 hash")
    final = dest/f"checkpoint-{steps}"
    require(adapter_hashes(final)["adapter_model.safetensors"] != CFG["w0"][size], "no update")
    stats = dict(steps=steps, pairs=len(packed), seconds=time.monotonic()-started, resumed=bool(resume),
                 supervised_tokens=sum(sum(t!=-100 for t in r["labels"]) for p in records for r in p["features"]),
                 input_tokens=sum(len(r["labels"]) for p in records for r in p["features"]),
                 peak_mib=torch.cuda.max_memory_allocated()/2**20, order_sha256=digest(order),
                 hashes={str(n):adapter_hashes(dest/f"checkpoint-{n}") for n in (per,steps)})
    if smoke:
        del trainer, model
        gc.collect()
        torch.cuda.empty_cache()
        loaded = load(snap,final,False)
        infer(loaded,packed[0],pad)
        require(resume is not None, "smoke did not resume")
        stats["reload"] = True
    immutable_json(dest/"summary.json", stats)
    print("TRAINED", group, steps, stats["seconds"], stats["peak_mib"])


def select(size, group, snap):
    path = OUT/"fit"/size/group
    fit = read_json(path/"summary.json")
    require(fit["steps"]==200 and fit["pairs"]==1600, "formal")
    args = SimpleNamespace(data=DATA, out=OUT, size=size)
    scores = {}
    for step in (100,200):
        ck = path/f"checkpoint-{step}"
        verify_checkpoint(ck)
        require(adapter_hashes(ck)==fit["hashes"][str(step)], "adapter")
        score = evaluate(args, snap, BASE, group, "validation", ck)
        scores[step] = {k:score[k] for k in ("first_ok","false_alarm","joint_ok","invalid")}
    best = best_checkpoint(scores)
    chosen = path/f"checkpoint-{best}"
    immutable_json(OUT/"selection"/size/(group+".json"),
                   dict(validation=scores, selected_step=best, hashes=adapter_hashes(chosen)))
    for split in SPLITS:
        evaluate(args, snap, BASE, group, split, chosen)


def report(size):
    stats = {}
    for split in SPLITS:
        stats[split] = {}
        rows = {}
        gold = {r["id"]:r["target"] for r in frozen(split)}
        for g in ("w0","w1","w2"):
            folder = OUT/"eval"/size/g/split
            records = [json.loads(line) for line in (folder/"details.jsonl").read_bytes().splitlines()]
            scores = summarize(records)
            stored = read_json(folder/"summary.json")
            require(dict(control=stored["control"], **scores)==stored, "summary mismatch")
            rows[g] = {r["id"]:r for r in records}
            require(rows[g].keys()==gold.keys() and len(records)==len(gold), "id mismatch")
            for r in records:
                truth = gold[r["id"]]
                require((r["expected_first"],r["expected_evidence"]) ==
                        (truth["first_step"],truth["evidence_step"]), "gold mismatch")
            stats[split][g] = scores
            print(split,g,scores["first_ok"],scores["joint_ok"],scores["false_alarm"],scores["positions"])
        for g in ("w0","w1"):
            delta = {}
            for k in ("first_ok","joint_ok"):
                for b in (True,False):
                    delta[k+("_gain" if b else "_loss")] = [x for x in gold if rows[g][x][k]!=b and rows["w2"][x][k]==b]
            delta["evidence_only"] = [x for x in gold if rows[g][x]["first_step"]==rows["w2"][x]["first_step"]
                    and rows[g][x]["evidence_step"]!=rows["w2"][x]["evidence_step"]]
            stats[split]["w2_vs_"+g] = delta
    immutable_json(OUT/size/"report.json", stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode",choices=["prepare","check","smoke","train","select","report"])
    p.add_argument("size",choices=["4b","1.7b"])
    p.add_argument("group",nargs="?",choices=["w1","w2"])
    p.add_argument("--stop",action="store_true")
    a = p.parse_args()
    require(shutil.disk_usage(ROOT).free > 3*2**30, "insufficient space")
    if a.mode=="prepare":
        return prepare()
    if a.mode=="report":
        return report(a.size)
    from huggingface_hub import snapshot_download
    snap = Path(snapshot_download(MODELS[a.size],local_files_only=True))
    w0 = start(a.size)
    if a.mode=="select":
        return select(a.size,a.group,snap)
    packed,tok,meta = features(a.size,snap,w0)
    if a.mode=="check":
        replay(a.size,snap,w0)
        print("max length",meta["max_length"],meta["encodings_sha256"])
        return
    smoke = a.mode=="smoke"
    require(smoke or not a.stop, "stop only in smoke")
    train(a.size,a.group,snap,w0,packed,tok.pad_token_id,meta,OUT/"smoke" if smoke else OUT,smoke,a.stop)


if __name__ == "__main__":
    main()

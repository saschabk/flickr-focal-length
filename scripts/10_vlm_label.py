"""Step 10 - label image types with a vision-language model (VLM) instead of CLIP.

CLIP zero-shot labels agree with careful human-style labels only ~69% of the time, and
the type model trained on them stopped improving with more data - the labels are the
bottleneck. A VLM reads the written labeling rules (src/flickrfocal/labeling.py) and
applies them per image, like a human labeler would.

Backends
  claude  Anthropic API (default model claude-opus-5-5; --model claude-sonnet-5-5 or
          claude-haiku-5-5 are cheaper). Needs ANTHROPIC_API_KEY (or `ant auth login`).
          --mode sync   concurrent requests, results immediately, refusal fallback on
          --mode batch  Message Batches API: 50% cheaper, results usually within an hour
  local   Open model on your GPU (default Qwen/Qwen2.5-VL-7B-Instruct, 4-bit). Free, slower.
          Scores the five label words in one forward pass, so it can't answer off-format.

Labels go to data/labels/vlm_labels.csv (resumable; one row per image and model).
Downstream scripts use them automatically: label priority = your gold labels > VLM > CLIP.

Run:  python scripts/10_vlm_label.py --backend local --subset review --evaluate     # validate first
      python scripts/10_vlm_label.py --backend claude --subset review --evaluate    # needs API key
      python scripts/10_vlm_label.py --backend claude --dry-run                      # cost estimate
      python scripts/10_vlm_label.py --backend claude --mode batch                  # everything
      python scripts/10_vlm_label.py --backend local                                # everything
"""
import argparse
import base64
import csv
import io
import json
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from flickrfocal import data, paths
from flickrfocal.labeling import LABELING_RULES

LABELS = paths.TYPE_CLASSES + ["unsure"]
SYSTEM = (
    "You label photos for a photography research dataset. Classify each photo into exactly one "
    "image type using these rules:\n\n" + LABELING_RULES +
    "\nThe rules are about what the photo is OF and why it was taken. Do not use framing, crop, "
    "background blur, or how wide the view looks as evidence: the dataset studies whether those "
    "relate to the type, so they must not define it. Use 'unsure' only when the rules genuinely "
    "do not decide it."
)
SCHEMA = {
    "type": "object",
    "properties": {"label": {"type": "string", "enum": LABELS},
                   "confidence": {"type": "string", "enum": ["high", "medium", "low"]}},
    "required": ["label", "confidence"],
    "additionalProperties": False,
}
LOCAL_QUESTION = "What type of photo is this? Answer with exactly one word: portrait, landscape, mix, other, or unsure."
# USD per 1M tokens (input, output) - Anthropic list prices as cached on 2026-11-03; check current pricing.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
SERVER_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5", "claude-fable-5-1", "claude-fable-5-2"}
FIELDS = ["flickr_id", "vlm_label", "vlm_confidence", "model", "backend", "input_tokens", "output_tokens",
          "stop_reason", "labeled_at"]
REVIEW_LABELS = paths.LABELS / "review_labels_claude.csv"
BATCH_STATE = paths.LABELS / "vlm_batches.json"
_lock = threading.Lock()


# ------------------------------------------------------------------ shared helpers
def encode_jpeg(rel_path: str, max_side: int) -> tuple[str, int, int]:
    with Image.open(paths.ROOT / rel_path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return base64.standard_b64encode(buf.getvalue()).decode(), im.width, im.height


def select_rows(subset: str, model: str, limit: int, seed: int) -> pd.DataFrame:
    t = data.downloaded()
    if subset == "review":
        t = t[t["flickr_id"].isin(pd.read_csv(REVIEW_LABELS)["flickr_id"])]
    elif subset == "gold":
        t = t[t["flickr_id"].isin(pd.read_csv(paths.GOLD_LABELS)["flickr_id"])]
    elif subset == "test":
        meta = pd.read_parquet(paths.METADATA, columns=["flickr_id", "split"])
        t = t[t["flickr_id"].isin(meta.loc[meta["split"].eq("test"), "flickr_id"])]
    done = existing(model)
    t = t[~t["flickr_id"].isin(done)].sample(frac=1, random_state=seed)
    return t.head(limit) if limit else t


def existing(model: str) -> set:
    if not paths.VLM_LABELS.exists():
        return set()
    v = pd.read_csv(paths.VLM_LABELS)
    ok = v["model"].eq(model) & v["vlm_label"].isin(LABELS)  # errors / refusals are retried
    return set(v.loc[ok, "flickr_id"])


class Writer:
    def __init__(self):
        new = not paths.VLM_LABELS.exists()
        self.fh = open(paths.VLM_LABELS, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.fh, fieldnames=FIELDS)
        if new:
            self.w.writeheader()

    def __call__(self, row: dict):
        with _lock:
            self.w.writerow({k: row.get(k, "") for k in FIELDS})
            self.fh.flush()

    def close(self):
        self.fh.close()


def stamp(row: dict) -> dict:
    row["labeled_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return row


# ------------------------------------------------------------------ Claude backend
def claude_params(model: str, effort: str, b64: str) -> dict:
    return dict(
        model=model,
        max_tokens=1024,  # thinking counts toward max_tokens; the answer itself is ~20 tokens
        system=SYSTEM,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
            {"type": "text", "text": "Classify this photo."},
        ]}],
    )


def parse_claude(fid: int, msg, model: str) -> dict:
    row = {"flickr_id": fid, "model": model, "backend": "claude", "stop_reason": msg.stop_reason,
           "input_tokens": msg.usage.input_tokens, "output_tokens": msg.usage.output_tokens}
    if msg.stop_reason == "refusal":
        row["vlm_label"] = "refused"
        return stamp(row)
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        out = json.loads(text)
        row["vlm_label"], row["vlm_confidence"] = out["label"], out["confidence"]
    except (json.JSONDecodeError, KeyError, TypeError):
        row["vlm_label"] = "parse_error"
    return stamp(row)


def claude_sync(rows: pd.DataFrame, args, write) -> None:
    import anthropic
    client = anthropic.Anthropic(max_retries=6)
    fallbacks = args.model in SERVER_FALLBACK_MODELS and not args.no_fallbacks
    if fallbacks:
        print("Refusal fallback is ON (server-side 'default' routing); --no-fallbacks turns it off.")

    def one(fid, rel):
        b64, _, _ = encode_jpeg(rel, args.max_side)
        params = claude_params(args.model, args.effort, b64)
        try:
            if fallbacks:
                msg = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default", **params)
            else:
                msg = client.messages.create(**params)
            return parse_claude(fid, msg, args.model)
        except anthropic.AuthenticationError:
            raise
        except anthropic.BadRequestError as e:
            return stamp({"flickr_id": fid, "model": args.model, "backend": "claude", "vlm_label": "error",
                          "stop_reason": f"bad_request: {str(e.message)[:120]}"})
        except anthropic.APIStatusError as e:
            return stamp({"flickr_id": fid, "model": args.model, "backend": "claude", "vlm_label": "error",
                          "stop_reason": f"api_{e.status_code}"})
        except anthropic.APIConnectionError:
            return stamp({"flickr_id": fid, "model": args.model, "backend": "claude", "vlm_label": "error",
                          "stop_reason": "connection"})

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(one, int(f), p) for f, p in zip(rows["flickr_id"], rows["image_path"])]
        for f in tqdm(as_completed(futs), total=len(futs), unit="img"):
            write(f.result())


def claude_batch(rows: pd.DataFrame, args, write) -> None:
    """Submit in chunks (<= 256 MB / 100K requests per batch), poll, collect. Resumable via BATCH_STATE."""
    import anthropic
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    client = anthropic.Anthropic()
    state = json.loads(BATCH_STATE.read_text()) if BATCH_STATE.exists() else {}
    pending = {bid: s for bid, s in state.items() if not s.get("collected") and s["model"] == args.model}
    in_flight = {int(i) for s in pending.values() for i in s["ids"]}
    todo = rows[~rows["flickr_id"].isin(in_flight)]
    print(f"{len(pending)} earlier batch(es) still to collect; {len(todo):,} new images to submit.")
    print("Note: batch requests can't use refusal fallbacks; refused images are recorded and retried "
          "by a later --mode sync run.")
    for start in range(0, len(todo), args.batch_chunk):
        chunk = todo.iloc[start:start + args.batch_chunk]
        reqs = []
        for fid, rel in tqdm(zip(chunk["flickr_id"], chunk["image_path"]), total=len(chunk), desc="encoding"):
            b64, _, _ = encode_jpeg(rel, args.max_side)
            reqs.append(Request(custom_id=f"f{int(fid)}",
                                params=MessageCreateParamsNonStreaming(**claude_params(args.model, args.effort, b64))))
        b = client.messages.batches.create(requests=reqs)
        state[b.id] = {"model": args.model, "ids": [int(i) for i in chunk["flickr_id"]], "collected": False,
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        BATCH_STATE.write_text(json.dumps(state))
        pending[b.id] = state[b.id]
        print(f"submitted batch {b.id} ({len(reqs):,} images)")
    while pending:
        for bid in list(pending):
            b = client.messages.batches.retrieve(bid)
            if b.processing_status != "ended":
                continue
            for r in client.messages.batches.results(bid):
                fid = int(r.custom_id[1:])
                if r.result.type == "succeeded":
                    write(parse_claude(fid, r.result.message, args.model))
                else:
                    write(stamp({"flickr_id": fid, "model": args.model, "backend": "claude",
                                 "vlm_label": "error", "stop_reason": f"batch_{r.result.type}"}))
            state[bid]["collected"] = True
            BATCH_STATE.write_text(json.dumps(state))
            del pending[bid]
            print(f"collected batch {bid}")
        if pending:
            print(f"{len(pending)} batch(es) still processing - checking again in 60 s (safe to stop and re-run later)")
            time.sleep(60)


def claude_dry_run(args) -> None:
    """Rough cost estimate without calling the API (image tokens ~ width*height/750)."""
    t = data.downloaded()
    sample = t.sample(min(200, len(t)), random_state=0)
    img_tok = np.mean([math.ceil(w * h / 750) for w, h in
                       (encode_jpeg(p, args.max_side)[1:] for p in sample["image_path"])])
    in_tok = img_tok + len(SYSTEM) / 3.5 + 20
    out_tok = 150  # ~20 answer tokens + low-effort thinking; measure with --subset review
    n = len(t) - len(existing(args.model))
    print(f"~{in_tok:.0f} input + ~{out_tok} output tokens per image (rough), {n:,} images to label")
    for m, (pi, po) in PRICES.items():
        c = n * (in_tok * pi + out_tok * po) / 1e6
        print(f"  {m:20s} sync ~${c:,.0f}   batch ~${c / 2:,.0f}")
    print("Run --subset review --evaluate to measure real token use and accuracy on 185 images first.")


# ------------------------------------------------------------------ local backend
def local_label(rows: pd.DataFrame, args, write) -> None:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    quant = {"4bit": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                        bnb_4bit_compute_dtype=torch.bfloat16),
             "8bit": BitsAndBytesConfig(load_in_8bit=True), "none": None}[args.quant]
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0",
                                                        quantization_config=quant).eval()
    proc = AutoProcessor.from_pretrained(args.model)
    proc.tokenizer.padding_side = "left"
    tok = proc.tokenizer
    cand = {}
    for lab in LABELS:  # first token of each spelling the model might start its answer with
        cand[lab] = sorted({tok.encode(v, add_special_tokens=False)[0]
                            for v in (lab, lab.capitalize(), " " + lab, " " + lab.capitalize())})
    flat = [i for ids in cand.values() for i in ids]
    assert len(flat) == len(set(flat)), f"label tokens overlap: {cand}"

    items = list(zip(rows["flickr_id"].astype(int), rows["image_path"]))
    for s in tqdm(range(0, len(items), args.batch_size), unit="batch"):
        chunk = items[s:s + args.batch_size]
        ims = []
        for _, rel in chunk:
            with Image.open(paths.ROOT / rel) as im:
                im = im.convert("RGB")
                im.thumbnail((args.max_side, args.max_side))
                ims.append(im.copy())
        msgs = [[{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                 {"role": "user", "content": [{"type": "image", "image": im},
                                              {"type": "text", "text": LOCAL_QUESTION}]}] for im in ims]
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            p = model(**inputs).logits[:, -1, :].float().softmax(-1)
        scores = torch.stack([p[:, cand[lab]].sum(-1) for lab in LABELS], dim=1)
        scores = scores / scores.sum(1, keepdim=True)
        for (fid, _), sc in zip(chunk, scores.cpu().numpy()):
            j = int(sc.argmax())
            write(stamp({"flickr_id": fid, "vlm_label": LABELS[j], "vlm_confidence": f"{sc[j]:.3f}",
                         "model": args.model, "backend": "local", "stop_reason": "scored"}))


# ------------------------------------------------------------------ evaluation
def evaluate(model: str) -> None:
    from sklearn.metrics import accuracy_score, f1_score
    v = pd.read_csv(paths.VLM_LABELS)
    v = v[v["model"].eq(model)].drop_duplicates("flickr_id", keep="last")
    refs = []
    if paths.GOLD_LABELS.exists():
        refs.append(("your gold labels", pd.read_csv(paths.GOLD_LABELS)))
    if REVIEW_LABELS.exists():
        refs.append(("review labels by Claude (proxy; biased toward a Claude labeler)", pd.read_csv(REVIEW_LABELS)))
    pl = pd.read_parquet(paths.PSEUDO_LABELS)[["flickr_id", "pseudo_label"]] if paths.PSEUDO_LABELS.exists() else None
    lines = [f"## VLM labeling check: {model}  ({time.strftime('%Y-%m-%d %H:%M')})\n"]
    for name, ref in refs:
        ref = ref[ref["label"].isin(paths.TYPE_CLASSES)].drop_duplicates("flickr_id", keep="last")
        j = ref.merge(v, on="flickr_id")
        if pl is not None:
            j = j.merge(pl, on="flickr_id", how="left")
        if len(j) < 20:
            continue
        idx = {c: i for i, c in enumerate(LABELS)}
        y = j["label"].map(idx).to_numpy()
        p = j["vlm_label"].map(idx).fillna(-1).astype(int).to_numpy()
        lab4 = list(range(4))
        lines.append(f"**Against {name}** ({len(j)} images)\n")
        lines.append(f"- VLM: accuracy **{accuracy_score(y, p):.3f}**, macro-F1 {f1_score(y, p, labels=lab4, average='macro', zero_division=0):.3f}, "
                     f"'unsure' {np.mean(p == 4):.0%}")
        if pl is not None and j["pseudo_label"].notna().all():
            pc = j["pseudo_label"].map(idx).to_numpy()
            lines.append(f"- CLIP pseudo-labels on the same images: accuracy {accuracy_score(y, pc):.3f}, "
                         f"macro-F1 {f1_score(y, pc, labels=lab4, average='macro', zero_division=0):.3f}")
        per = []
        for c in paths.TYPE_CLASSES:
            k = idx[c]
            tp = int(((p == k) & (y == k)).sum())
            per.append(f"{c} P {tp / max(1, (p == k).sum()):.2f} / R {tp / max(1, (y == k).sum()):.2f}")
        lines.append("- per class: " + " | ".join(per) + "\n")
    if v["backend"].eq("claude").any():
        it, ot = v["input_tokens"].astype(float).mean(), v["output_tokens"].astype(float).mean()
        pi, po = PRICES.get(model, (np.nan, np.nan))
        per_img = (it * pi + ot * po) / 1e6
        n_all = len(data.downloaded())
        lines.append(f"Measured tokens/image: {it:.0f} in, {ot:.0f} out -> ${per_img:.4f}/image; "
                     f"all {n_all:,} images ~${per_img * n_all:,.0f} (sync) / ~${per_img * n_all / 2:,.0f} (batch).\n")
    text = "\n".join(lines)
    print(text)
    with open(paths.REPORTS / "vlm_labeling.md", "a", encoding="utf-8") as fh:
        fh.write(text + "\n")


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["claude", "local"], required=True)
    ap.add_argument("--model", default=None, help="claude: claude-opus-5-5 (default) / claude-sonnet-5-5 / "
                    "claude-haiku-5-5; local: any Hugging Face image-text-to-text model")
    ap.add_argument("--subset", choices=["all", "review", "gold", "test"], default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-side", type=int, default=None, help="downscale images (default 512 claude / 448 local)")
    ap.add_argument("--evaluate", action="store_true", help="score against gold / review labels afterwards")
    # claude
    ap.add_argument("--mode", choices=["sync", "batch"], default="sync")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--batch-chunk", type=int, default=2000, help="images per submitted batch (keeps it < 256 MB)")
    ap.add_argument("--no-fallbacks", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="claude: estimate cost, no API calls")
    # local
    ap.add_argument("--quant", choices=["4bit", "8bit", "none"], default="4bit")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()
    args.model = args.model or ("claude-opus-5-5" if args.backend == "claude" else "Qwen/Qwen2.5-VL-7B-Instruct")
    args.max_side = args.max_side or (512 if args.backend == "claude" else 448)
    paths.ensure_dirs()

    if args.backend == "claude" and args.dry_run:
        return claude_dry_run(args)
    rows = select_rows(args.subset, args.model, args.limit, args.seed)
    print(f"{args.backend} / {args.model}: {len(rows):,} images to label ({args.subset})")
    if len(rows):
        write = Writer()
        try:
            if args.backend == "local":
                local_label(rows, args, write)
            elif args.mode == "batch":
                claude_batch(rows, args, write)
            else:
                claude_sync(rows, args, write)
        finally:
            write.close()
    v = pd.read_csv(paths.VLM_LABELS) if paths.VLM_LABELS.exists() else pd.DataFrame(columns=FIELDS)
    print(v[v["model"].eq(args.model)].drop_duplicates("flickr_id", keep="last")["vlm_label"].value_counts().to_string())
    if args.evaluate:
        evaluate(args.model)


if __name__ == "__main__":
    main()

import glob
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

DATA_DIR = "data"
OUT_DIR = "outputs"
MODEL_OUT = "models/scibert_rationale"
BACKBONE = "allenai/scibert_scivocab_uncased"
MAX_LEN = 256
BATCH_SIZE = 32
EPOCHS = 3
LR = 2e-5
SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_corpus(path):
    corpus = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[int(doc["doc_id"])] = doc
    return corpus


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_fold1_val_ids(train_records):
    """Loads Fold 1 validation claim IDs from repo, or creates a deterministic 15% stratified split."""
    candidates = glob.glob(os.path.join(DATA_DIR, "**", "fold_1", "*dev*.jsonl"), recursive=True)
    if candidates:
        with open(candidates[0], "r", encoding="utf-8") as f:
            val_ids = {json.loads(line)["id"] for line in f}
        print(f"Loaded {len(val_ids)} validation claims from {candidates[0]}")
        return val_ids

    rng = random.Random(SEED)
    ids = [r["id"] for r in train_records]
    rng.shuffle(ids)
    val_ids = set(ids[: int(0.15 * len(ids))])
    print(f"Created deterministic 15% validation split ({len(val_ids)} claims).")
    return val_ids


def build_training_pairs(train_records, corpus, seed=SEED):
    """Builds [claim; sentence] pairs with gold positives, gold-abstract negatives, and Stage 1 hard negatives."""
    rng = random.Random(seed)
    pairs, labels = [], []

    for rec in train_records:
        claim = rec["claim"]
        ev = rec.get("evidence", {})
        gold_doc_ids = {int(did) for did in ev.keys()}

        # 1. Sentences from gold abstracts (positives + in-document negatives)
        for did_str, rat_list in ev.items():
            did = int(did_str)
            sents = corpus[did]["abstract"]
            pos_idx = {idx for group in rat_list for idx in group["sentences"]}
            for idx, sent in enumerate(sents):
                pairs.append((claim, sent))
                labels.append(1 if idx in pos_idx else 0)

        # 2. Hard negatives from top-retrieved non-gold abstracts
        non_gold_docs = [did for did in rec["retrieved_doc_ids"][:5] if did not in gold_doc_ids]
        hard_sents = []
        for did in non_gold_docs[:3]:
            for sent in corpus[did]["abstract"]:
                hard_sents.append(sent)

        # Sample up to 6 hard negatives per claim to keep training fast and focused
        if hard_sents:
            sampled = rng.sample(hard_sents, min(len(hard_sents), 6))
            for sent in sampled:
                pairs.append((claim, sent))
                labels.append(0)

    return pairs, labels


class PairDataset(Dataset):
    def __init__(self, pairs, labels, tokenizer, max_len=MAX_LEN):
        self.encodings = tokenizer(
            [p[0] for p in pairs],
            [p[1] for p in pairs],
            truncation=True,
            max_length=max_len,
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = float(self.labels[idx])
        return item


@torch.no_grad()
def score_candidates(records, corpus, model, tokenizer, device, top_k=5):
    """Scores every sentence in the top-k retrieved abstracts for each claim."""
    model.eval()
    all_pairs = []
    index_map = []  # (rec_idx, doc_id, sent_idx)

    for r_idx, rec in enumerate(records):
        for did in rec["retrieved_doc_ids"][:top_k]:
            for s_idx, sent in enumerate(corpus[did]["abstract"]):
                all_pairs.append((rec["claim"], sent))
                index_map.append((r_idx, did, s_idx))

    probs_all = []
    for i in range(0, len(all_pairs), 128):
        batch = all_pairs[i : i + 128]
        enc = tokenizer(
            [b[0] for b in batch],
            [b[1] for b in batch],
            padding=True,
            truncation=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        ).to(device)
        logits = model(**enc).logits.squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy().tolist()
        if isinstance(probs, float):
            probs = [probs]
        probs_all.extend(probs)

    scored = [{} for _ in range(len(records))]
    for (r_idx, did, s_idx), p in zip(index_map, probs_all):
        scored[r_idx].setdefault(did, []).append((s_idx, float(p)))
    return scored


def select_sentences(doc_scores, mode="threshold", tau=0.5, max_sents=3):
    """Selects rationale sentence indices per abstract."""
    # Sort sentences by descending probability
    ranked = sorted(doc_scores, key=lambda x: x[1], reverse=True)
    if mode == "top1":
        chosen = [s_idx for s_idx, p in ranked[:1] if p >= tau]
    elif mode == "top2":
        chosen = [s_idx for s_idx, p in ranked[:2] if p >= tau]
    else:  # threshold capped at max_sents
        chosen = [s_idx for s_idx, p in ranked if p >= tau][:max_sents]
    return sorted(chosen)


def eval_sentence_f1(records, scored_list, mode="threshold", tau=0.5, max_sents=3):
    """Computes SciFact official sentence-level Precision, Recall, and F1 across all claims."""
    tp = fp = fn = 0
    for rec, doc_map in zip(records, scored_list):
        gold_tuples = set()
        for did_str, rat_list in rec.get("evidence", {}).items():
            did = int(did_str)
            for group in rat_list:
                for s_idx in group["sentences"]:
                    gold_tuples.add((did, s_idx))

        pred_tuples = set()
        for did, s_scores in doc_map.items():
            chosen = select_sentences(s_scores, mode=mode, tau=tau, max_sents=max_sents)
            for s_idx in chosen:
                pred_tuples.add((did, s_idx))

        tp += len(gold_tuples & pred_tuples)
        fp += len(pred_tuples - gold_tuples)
        fn += len(gold_tuples - pred_tuples)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def main():
    set_seed()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_OUT, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Stage 2 on device: {device}")

    corpus = load_corpus(os.path.join(DATA_DIR, "corpus.jsonl"))
    train_all = load_json(os.path.join(OUT_DIR, "stage1_train.json"))
    dev_records = load_json(os.path.join(OUT_DIR, "stage1_dev.json"))

    val_ids = get_fold1_val_ids(train_all)
    tr_records = [r for r in train_all if r["id"] not in val_ids]
    va_records = [r for r in train_all if r["id"] in val_ids]

    pairs, labels = build_training_pairs(tr_records, corpus)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    pos_weight = min(n_neg / max(n_pos, 1), 5.0)
    print(f"Train pairs: {len(labels)} (pos={n_pos}, neg={n_neg}, pos_weight={pos_weight:.2f})")

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModelForSequenceClassification.from_pretrained(BACKBONE, num_labels=1).to(device)

    train_ds = PairDataset(pairs, labels, tokenizer)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collator)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}"):
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        print(f"Epoch {epoch} train loss: {running_loss / len(train_loader):.4f}")

    model.save_pretrained(MODEL_OUT)
    tokenizer.save_pretrained(MODEL_OUT)
    print(f"Saved rationale model to {MODEL_OUT}")

    # Tune threshold tau on Fold 1 validation split (never on dev)
    va_scored = score_candidates(va_records, corpus, model, tokenizer, device, top_k=5)
    best_tau, best_f1 = 0.5, -1.0
    for tau in np.arange(0.30, 0.86, 0.05):
        tau = round(float(tau), 2)
        m = eval_sentence_f1(va_records, va_scored, mode="threshold", tau=tau, max_sents=3)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_tau = tau
    print(f"\nBest Fold-1 validation threshold (|S|<=3): tau={best_tau:.2f} (Val Sentence F1={best_f1:.3f})")

    # Evaluate on Dev (N=300 claims) and compare selection rules
    dev_scored = score_candidates(dev_records, corpus, model, tokenizer, device, top_k=5)
    print("\n=== Stage 2 Dev Sentence Selection Results (N=300 claims) ===")
    header = f"{'Selection Rule':<24} | {'Prec':>6} | {'Rec':>6} | {'F1':>6}"
    print(header)
    print("-" * len(header))
    stage2_metrics = {}
    for label, mode in [
        (f"Top-1 (tau={best_tau:.2f})", "top1"),
        (f"Top-2 (tau={best_tau:.2f})", "top2"),
        (f"Threshold tau={best_tau:.2f} (<=3)", "threshold"),
    ]:
        m = eval_sentence_f1(dev_records, dev_scored, mode=mode, tau=best_tau, max_sents=3)
        stage2_metrics[label] = m
        print(f"{label:<24} | {m['precision']:>6.3f} | {m['recall']:>6.3f} | {m['f1']:>6.3f}")

    with open(os.path.join(OUT_DIR, "stage2_metrics.json"), "w") as f:
        json.dump({"best_tau": best_tau, "dev_results": stage2_metrics}, f, indent=2)

    # Export dev candidates & selected rationales for Stage 3
    dev_out = []
    for rec, doc_map in zip(dev_records, dev_scored):
        candidates = []
        for did in rec["retrieved_doc_ids"][:5]:
            s_scores = doc_map.get(did, [])
            chosen = select_sentences(s_scores, mode="threshold", tau=best_tau, max_sents=3)
            sents = corpus[did]["abstract"]
            candidates.append(
                {
                    "doc_id": did,
                    "title": corpus[did]["title"],
                    "sentences": sents,
                    "probs": [round(p, 5) for _, p in sorted(s_scores, key=lambda x: x[0])],
                    "selected_sent_ids": chosen,
                    "selected_sentences": [sents[i] for i in chosen],
                }
            )
        dev_out.append(
            {
                "id": rec["id"],
                "claim": rec["claim"],
                "evidence": rec.get("evidence", {}),
                "cited_doc_ids": rec.get("cited_doc_ids", []),
                "candidates": candidates,
            }
        )

    out_path = os.path.join(OUT_DIR, "stage2_dev.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(dev_out, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

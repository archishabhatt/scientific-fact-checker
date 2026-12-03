import glob
import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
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
RAT_MODEL_DIR = "models/scibert_rationale"
SCIBERT_OUT = "models/scibert_stance"
DEBERTA_OUT = "models/deberta_stance"

SCIBERT_BACKBONE = "allenai/scibert_scivocab_uncased"
DEBERTA_BACKBONE = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

MAX_LEN = 256
BATCH_SIZE = 16
SEED = 42

CLASSES = ["SUPPORT", "CONTRADICT", "NOT ENOUGH INFO"]
LABEL2ID = {"SUPPORT": 0, "CONTRADICT": 1, "NOT ENOUGH INFO": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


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
    candidates = glob.glob(os.path.join(DATA_DIR, "**", "fold_1", "*dev*.jsonl"), recursive=True)
    if candidates:
        with open(candidates[0], "r", encoding="utf-8") as f:
            return {json.loads(line)["id"] for line in f}
    rng = random.Random(SEED)
    ids = [r["id"] for r in train_records]
    rng.shuffle(ids)
    return set(ids[: int(0.15 * len(ids))])


@torch.no_grad()
def score_doc_sentences(claim, doc_sents, rat_model, rat_tok, device):
    if not doc_sents:
        return []
    enc = rat_tok(
        [claim] * len(doc_sents),
        doc_sents,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    ).to(device)
    probs = torch.sigmoid(rat_model(**enc).logits.squeeze(-1)).cpu().numpy()
    if probs.ndim == 0:
        probs = np.array([float(probs)])
    return probs.tolist()


@torch.no_grad()
def build_val_stage2_candidates(va_records, corpus, rat_model, rat_tok, device, tau=0.85, top_k=5):
    """Builds Stage 2 candidate structures on Fold 1 validation for threshold tuning."""
    rat_model.eval()
    val_out = []
    for rec in tqdm(va_records, desc="Preparing Fold-1 validation candidates"):
        claim = rec["claim"]
        candidates = []
        for did in rec["retrieved_doc_ids"][:top_k]:
            sents = corpus[did]["abstract"]
            probs = score_doc_sentences(claim, sents, rat_model, rat_tok, device)
            ranked = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)
            chosen = sorted([idx for idx, p in ranked if p >= tau][:3])
            candidates.append(
                {
                    "doc_id": did,
                    "sentences": sents,
                    "selected_sent_ids": chosen,
                    "selected_sentences": [sents[i] for i in chosen],
                }
            )
        val_out.append(
            {
                "id": rec["id"],
                "claim": claim,
                "evidence": rec.get("evidence", {}),
                "candidates": candidates,
            }
        )
    return val_out


@torch.no_grad()
def build_balanced_train_data(tr_records, corpus, rat_model, rat_tok, device, seed=SEED):
    rng = random.Random(seed)
    rat_model.eval()
    pairs, labels = [], []

    for rec in tqdm(tr_records, desc="Building balanced Stage 3 training data"):
        claim = rec["claim"]
        ev = rec.get("evidence", {})
        gold_doc_ids = {int(did) for did in ev.keys()}

        # 1. Gold rationales for SUPPORT & CONTRADICT
        for did_str, rat_list in ev.items():
            did = int(did_str)
            sents = corpus[did]["abstract"]
            for group in rat_list:
                lbl = "CONTRADICT" if group["label"] == "REFUTE" else group["label"]
                ev_text = " ".join(sents[i] for i in sorted(group["sentences"]))
                pairs.append((claim, ev_text))
                labels.append(LABEL2ID[lbl])

        # 2. Balanced NEI distractors (1 per NEI claim + 40% of uncited refs on evidence claims)
        uncited_refs = [int(did) for did in rec.get("cited_doc_ids", []) if int(did) not in gold_doc_ids]
        if not uncited_refs:
            uncited_refs = [did for did in rec["retrieved_doc_ids"][:5] if did not in gold_doc_ids][:1]

        if len(gold_doc_ids) == 0:
            if uncited_refs:
                did = uncited_refs[0]
                sents = corpus[did]["abstract"]
                probs = score_doc_sentences(claim, sents, rat_model, rat_tok, device)
                top_idx = sorted(np.argsort(-np.array(probs))[:2].tolist())
                dist_text = " ".join(sents[i] for i in top_idx)
                pairs.append((claim, dist_text))
                labels.append(LABEL2ID["NOT ENOUGH INFO"])
            if rng.random() < 0.20:
                pairs.append((claim, ""))
                labels.append(LABEL2ID["NOT ENOUGH INFO"])
        elif uncited_refs and rng.random() < 0.40:
            did = uncited_refs[0]
            sents = corpus[did]["abstract"]
            probs = score_doc_sentences(claim, sents, rat_model, rat_tok, device)
            top_idx = sorted(np.argsort(-np.array(probs))[:2].tolist())
            dist_text = " ".join(sents[i] for i in top_idx)
            pairs.append((claim, dist_text))
            labels.append(LABEL2ID["NOT ENOUGH INFO"])

    return pairs, labels


class StanceDataset(Dataset):
    def __init__(self, pairs, labels, tokenizer, is_nli=False, label_map=None, max_len=MAX_LEN):
        # NLI models expect (premise=evidence, hypothesis=claim); SciBERT uses (claim, evidence)
        if is_nli:
            first = [p[1] if p[1] else "No relevant evidence found." for p in pairs]
            second = [p[0] for p in pairs]
        else:
            first = [p[0] for p in pairs]
            second = [p[1] for p in pairs]

        self.encodings = tokenizer(
            first,
            second,
            truncation=True,
            max_length=max_len,
        )
        self.labels = [label_map[y] if label_map else int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = int(self.labels[idx])
        return item


def compute_class_weights(mapped_labels, num_classes=3, power=0.75):
    counts = np.array([mapped_labels.count(i) for i in range(num_classes)], dtype=np.float32)
    weights = (counts.sum() / (num_classes * np.maximum(counts, 1.0))) ** power
    return torch.tensor(weights, dtype=torch.float32)


def train_verifier(
    backbone, save_dir, pairs, labels, device, epochs=3, lr=2e-5, is_nli=False
):
    os.makedirs(save_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(backbone, num_labels=3).float().to(device)

    if is_nli:
        l2id = {k.lower(): int(v) for k, v in model.config.label2id.items()}
        # Map canonical {0: SUP, 1: CON, 2: NEI} -> pretrained NLI head indices
        label_map = {
            0: l2id["entailment"],
            1: l2id["contradiction"],
            2: l2id["neutral"],
        }
    else:
        label_map = {0: 0, 1: 1, 2: 2}

    inv_label_map = {v: k for k, v in label_map.items()}
    ds = StanceDataset(pairs, labels, tokenizer, is_nli=is_nli, label_map=label_map)
    weights = compute_class_weights(ds.labels).to(device)
    print(f"\nTraining {backbone} (epochs={epochs}, lr={lr}, class_weights={weights.cpu().numpy().round(2)})")

    loader = DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=DataCollatorWithPadding(tokenizer)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in tqdm(loader, desc=f"Epoch {epoch}/{epochs}"):
            y = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            logits = model(**batch).logits
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()
        print(f"Epoch {epoch} train loss: {running_loss / len(loader):.4f}")

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    return model, tokenizer, inv_label_map


@torch.no_grad()
def predict_canonical_probs(pairs, model, tokenizer, inv_label_map, device, is_nli=False, batch_size=32):
    """Returns N x 3 probability matrix in canonical order [SUPPORT, CONTRADICT, NEI]."""
    if not pairs:
        return np.zeros((0, 3), dtype=np.float32)
    model.eval()
    probs_all = []
    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        if is_nli:
            first = [b[1] if b[1] else "No relevant evidence found." for b in batch]
            second = [b[0] for b in batch]
            max_l = 384
        else:
            first = [b[0] for b in batch]
            second = [b[1] for b in batch]
            max_l = MAX_LEN

        enc = tokenizer(
            first, second, padding=True, truncation=True, max_length=max_l, return_tensors="pt"
        ).to(device)
        raw_probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
        canon_probs = np.zeros_like(raw_probs)
        for model_idx, canon_idx in inv_label_map.items():
            canon_probs[:, canon_idx] = raw_probs[:, model_idx]
        probs_all.append(canon_probs)
    return np.vstack(probs_all)


def infer_claim_predictions(records, model, tokenizer, inv_label_map, device, is_nli=False, top_k=5, mode="predicted", min_conf=0.0):
    eval_pairs, meta = [], []
    for c_idx, rec in enumerate(records):
        claim = rec["claim"]
        ev = rec.get("evidence", {})
        if mode == "oracle" and len(ev) > 0:
            for did_str, rat_list in ev.items():
                did = int(did_str)
                cand = next((x for x in rec["candidates"] if x["doc_id"] == did), None)
                if cand is None:
                    continue
                union_sids = sorted({s for g in rat_list for s in g["sentences"]})
                ev_text = " ".join(cand["sentences"][i] for i in union_sids)
                eval_pairs.append((claim, ev_text))
                meta.append((c_idx, did, union_sids))
        else:
            for cand in rec["candidates"][:top_k]:
                did = cand["doc_id"]
                if mode == "full_abstract":
                    sids = list(range(len(cand["sentences"])))
                    ev_text = " ".join(cand["sentences"])
                else:
                    sids = cand["selected_sent_ids"]
                    if not sids:
                        continue
                    ev_text = " ".join(cand["selected_sentences"])
                eval_pairs.append((claim, ev_text))
                meta.append((c_idx, did, sids))

    probs = predict_canonical_probs(eval_pairs, model, tokenizer, inv_label_map, device, is_nli=is_nli)
    per_claim = [[] for _ in range(len(records))]
    for (c_idx, did, sids), p_vec in zip(meta, probs):
        pred_id = int(np.argmax(p_vec))
        pred_lbl = ID2LABEL[pred_id]
        conf = float(p_vec[pred_id])
        per_claim[c_idx].append((did, sids, pred_lbl, conf))

    outputs = []
    for rec, cand_preds in zip(records, per_claim):
        non_nei = [x for x in cand_preds if x[2] != "NOT ENOUGH INFO" and x[3] >= min_conf]
        if not non_nei:
            outputs.append({"id": rec["id"], "evidence": {}})
        else:
            best_did, best_sids, best_lbl, _ = max(non_nei, key=lambda x: x[3])
            outputs.append(
                {
                    "id": rec["id"],
                    "evidence": {str(best_did): {"sentences": best_sids, "label": best_lbl}},
                }
            )
    return outputs


def tune_min_conf(val_records, model, tokenizer, inv_label_map, device, is_nli=False):
    y_true = []
    for r in val_records:
        ev = r.get("evidence", {})
        if not ev:
            y_true.append("NOT ENOUGH INFO")
        else:
            lbl = next(iter({g["label"] for gs in ev.values() for g in gs}))
            y_true.append("CONTRADICT" if lbl == "REFUTE" else lbl)

    best_conf, best_f1 = 0.0, -1.0
    for mc in [0.0, 0.45, 0.55, 0.65, 0.75]:
        preds = infer_claim_predictions(
            val_records, model, tokenizer, inv_label_map, device, is_nli=is_nli, top_k=5, min_conf=mc
        )
        y_pred = [
            "NOT ENOUGH INFO"
            if not p["evidence"]
            else next(iter(p["evidence"].values()))["label"]
            for p in preds
        ]
        mf1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
        if mf1 > best_f1:
            best_f1 = mf1
            best_conf = mc
    print(f"Best Fold-1 confidence cutoff: min_conf={best_conf:.2f} (Val Macro-F1={best_f1:.3f})")
    return best_conf


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {path}")


def main():
    set_seed()
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Upgraded Stage 3 on device: {device}")

    corpus = load_corpus(os.path.join(DATA_DIR, "corpus.jsonl"))
    train_all = load_json(os.path.join(OUT_DIR, "stage1_train.json"))
    dev_stage2 = load_json(os.path.join(OUT_DIR, "stage2_dev.json"))

    val_ids = get_fold1_val_ids(train_all)
    tr_records = [r for r in train_all if r["id"] not in val_ids]
    va_records = [r for r in train_all if r["id"] in val_ids]

    rat_tok = AutoTokenizer.from_pretrained(RAT_MODEL_DIR)
    rat_model = AutoModelForSequenceClassification.from_pretrained(RAT_MODEL_DIR).to(device)

    pairs, labels = build_balanced_train_data(tr_records, corpus, rat_model, rat_tok, device)
    val_stage2 = build_val_stage2_candidates(va_records, corpus, rat_model, rat_tok, device, tau=0.85)
    del rat_model
    torch.cuda.empty_cache()

    counts = {ID2LABEL[i]: labels.count(i) for i in range(3)}
    print(f"Balanced Stage 3 training set: {len(labels)} examples -> {counts}")

    # 1. Balanced & Class-Weighted SciBERT Verifier (skip if already saved)
    if not os.path.exists(os.path.join(OUT_DIR, "preds_scibert_k5.jsonl")):
        sci_model, sci_tok, sci_inv = train_verifier(
        SCIBERT_BACKBONE, SCIBERT_OUT, pairs, labels, device, epochs=4, lr=2e-5, is_nli=False
    )
        sci_conf = tune_min_conf(val_stage2, sci_model, sci_tok, sci_inv, device, is_nli=False)
        save_jsonl(
            infer_claim_predictions(dev_stage2, sci_model, sci_tok, sci_inv, device, is_nli=False, top_k=5, min_conf=sci_conf),
            os.path.join(OUT_DIR, "preds_scibert_k5.jsonl"),
        )
        del sci_model
        torch.cuda.empty_cache()

    # 2. Fine-Tuned NLI-Initialized DeBERTa-v3 Verifier (Main Pipeline)
    deb_model, deb_tok, deb_inv = train_verifier(
        DEBERTA_BACKBONE, DEBERTA_OUT, pairs, labels, device, epochs=3, lr=1.5e-5, is_nli=True
    )
    deb_conf = tune_min_conf(val_stage2, deb_model, deb_tok, deb_inv, device, is_nli=True)

    save_jsonl(
        infer_claim_predictions(dev_stage2, deb_model, deb_tok, deb_inv, device, is_nli=True, top_k=3, min_conf=deb_conf),
        os.path.join(OUT_DIR, "preds_pipeline_k3.jsonl"),
    )
    save_jsonl(
        infer_claim_predictions(dev_stage2, deb_model, deb_tok, deb_inv, device, is_nli=True, top_k=5, min_conf=deb_conf),
        os.path.join(OUT_DIR, "preds_pipeline_k5.jsonl"),
    )
    save_jsonl(
        infer_claim_predictions(dev_stage2, deb_model, deb_tok, deb_inv, device, is_nli=True, top_k=5, mode="full_abstract", min_conf=deb_conf),
        os.path.join(OUT_DIR, "preds_full_abstract.jsonl"),
    )
    save_jsonl(
        infer_claim_predictions(dev_stage2, deb_model, deb_tok, deb_inv, device, is_nli=True, top_k=5, mode="oracle", min_conf=deb_conf),
        os.path.join(OUT_DIR, "preds_oracle_rationale.jsonl"),
    )


if __name__ == "__main__":
    main()

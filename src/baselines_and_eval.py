import json
import os
import re
import subprocess
import sys
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DATA_DIR = "data"
OUT_DIR = "outputs"
NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
CLASSES = ["SUPPORT", "CONTRADICT", "NOT ENOUGH INFO"]


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@torch.no_grad()
def run_deberta_nli(dev_stage2, out_path, mode="rationale", top_k=5):
    if os.path.exists(out_path):
        print(f"Using cached {out_path}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(device)
    model.eval()

    l2id = {k.lower(): int(v) for k, v in model.config.label2id.items()}
    ent_idx = l2id["entailment"]
    con_idx = l2id["contradiction"]
    neu_idx = l2id["neutral"]

    pairs, meta = [], []
    for c_idx, rec in enumerate(dev_stage2):
        claim = rec["claim"]
        for cand in rec["candidates"][:top_k]:
            did = cand["doc_id"]
            if mode == "full_abstract":
                sids = list(range(len(cand["sentences"])))
                premise = " ".join(cand["sentences"])
            else:
                sids = cand["selected_sent_ids"]
                if not sids:
                    continue
                premise = " ".join(cand["selected_sentences"])
            pairs.append((premise, claim))
            meta.append((c_idx, did, sids))

    probs_all = []
    for i in range(0, len(pairs), 32):
        batch = pairs[i : i + 32]
        enc = tokenizer(
            [b[0] for b in batch],
            [b[1] for b in batch],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(device)
        probs = torch.softmax(model(**enc).logits, dim=-1).cpu().numpy()
        probs_all.append(probs)
    probs_all = np.vstack(probs_all) if probs_all else np.zeros((0, 3))

    per_claim = [[] for _ in range(len(dev_stage2))]
    for (c_idx, did, sids), p_vec in zip(meta, probs_all):
        mapped = {
            "SUPPORT": float(p_vec[ent_idx]),
            "CONTRADICT": float(p_vec[con_idx]),
            "NOT ENOUGH INFO": float(p_vec[neu_idx]),
        }
        best_lbl = max(mapped, key=mapped.get)
        per_claim[c_idx].append((did, sids, best_lbl, mapped[best_lbl]))

    with open(out_path, "w", encoding="utf-8") as f:
        for rec, cand_preds in zip(dev_stage2, per_claim):
            non_nei = [x for x in cand_preds if x[2] != "NOT ENOUGH INFO"]
            if not non_nei:
                obj = {"id": rec["id"], "evidence": {}}
            else:
                best_did, best_sids, best_lbl, _ = max(non_nei, key=lambda x: x[3])
                obj = {
                    "id": rec["id"],
                    "evidence": {str(best_did): {"sentences": best_sids, "label": best_lbl}},
                }
            f.write(json.dumps(obj) + "\n")
    print(f"Saved {out_path}")


def patch_multivers_pl2():
    """Shims PyTorch Lightning 1.x APIs removed in Lightning 2.x inside external/multivers."""
    model_py = "external/multivers/multivers/model.py"
    pred_py = "external/multivers/multivers/predict.py"
    if os.path.exists(model_py):
        txt = open(model_py, "r", encoding="utf-8").read()
        txt = txt.replace(
            "from pytorch_lightning.core.decorators import auto_move_data",
            "def auto_move_data(fn):\n    return fn",
        )
        open(model_py, "w", encoding="utf-8").write(txt)
    if os.path.exists(pred_py):
        txt = open(pred_py, "r", encoding="utf-8").read()
        txt = re.sub(
            r"pl\.Trainer\(gpus=args\.gpus[^)]*\)",
            "pl.Trainer(accelerator='gpu' if torch.cuda.is_available() else 'cpu', devices=1, logger=False)",
            txt,
        )
        open(pred_py, "w", encoding="utf-8").write(txt)


def maybe_run_multivers(out_path):
    if os.path.exists(out_path):
        print(f"Using cached {out_path}")
        return True
    ckpt = "external/multivers/checkpoints/scifact.ckpt"
    if not os.path.exists(ckpt):
        return False
    try:
        patch_multivers_pl2()
        cmd = [
            sys.executable,
            "external/multivers/multivers/predict.py",
            "--checkpoint_path", ckpt,
            "--input_file", os.path.join(DATA_DIR, "claims_dev.jsonl"),
            "--corpus_file", os.path.join(DATA_DIR, "corpus.jsonl"),
            "--output_file", out_path,
        ]
        print("Running MultiVerS baseline...")
        subprocess.run(cmd, check=True)
        return os.path.exists(out_path)
    except Exception as e:
        print(f"[Warning] Skipping MultiVerS due to legacy PL/Python 3.13 incompatibility: {e}")
        return False


def get_gold_claim_label(claim_obj):
    ev = claim_obj.get("evidence", {})
    if not ev:
        return "NOT ENOUGH INFO"
    lbls = {g["label"] for groups in ev.values() for g in groups}
    lbl = next(iter(lbls))
    return "CONTRADICT" if lbl == "REFUTE" else lbl


def get_pred_claim_label(pred_obj):
    ev = pred_obj.get("evidence", {})
    if not ev:
        return "NOT ENOUGH INFO"
    first_doc = next(iter(ev.values()))
    lbl = first_doc["label"]
    return "CONTRADICT" if lbl == "REFUTE" else lbl


def eval_claim_level_with_bootstrap(gold_claims, pred_path, n_boot=1000, seed=42):
    pred_map = {p["id"]: p for p in load_jsonl(pred_path)}
    y_true = [get_gold_claim_label(c) for c in gold_claims]
    y_pred = [get_pred_claim_label(pred_map[c["id"]]) for c in gold_claims]

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)
    per_cls = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)

    rng = np.random.RandomState(seed)
    n = len(y_true)
    boot_acc, boot_macro = [], []
    boot_cls = {c: [] for c in CLASSES}
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)

    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, yp = y_true_arr[idx], y_pred_arr[idx]
        boot_acc.append(accuracy_score(yt, yp))
        boot_macro.append(f1_score(yt, yp, labels=CLASSES, average="macro", zero_division=0))
        pc = f1_score(yt, yp, labels=CLASSES, average=None, zero_division=0)
        for c_name, val in zip(CLASSES, pc):
            boot_cls[c_name].append(val)

    def ci(arr):
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "accuracy": float(acc),
        "accuracy_ci": ci(boot_acc),
        "macro_f1": float(macro_f1),
        "macro_f1_ci": ci(boot_macro),
        "per_class_f1": {
            c: {"f1": float(v), "ci": ci(boot_cls[c])} for c, v in zip(CLASSES, per_cls)
        },
    }


def eval_scifact_official(gold_claims, pred_path):
    """Exact implementation of allenai/scifact-evaluator four F1 metrics."""
    pred_map = {p["id"]: p.get("evidence", {}) for p in load_jsonl(pred_path)}

    def prf(tp, fp, fn):
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}

    abs_only_tp = abs_rat_tp = total_gold_docs = total_pred_docs = 0
    sent_sel_gold, sent_sel_pred = set(), set()
    sent_lbl_gold, sent_lbl_pred = set(), set()

    for c in gold_claims:
        cid = c["id"]
        gold_ev = c.get("evidence", {})
        pred_ev = pred_map.get(cid, {})

        gold_docs = {int(d): groups for d, groups in gold_ev.items()}
        pred_docs = {
            int(d): info
            for d, info in pred_ev.items()
            if info.get("label", "NOT ENOUGH INFO") != "NOT ENOUGH INFO"
        }

        total_gold_docs += len(gold_docs)
        total_pred_docs += len(pred_docs)

        for did, p_info in pred_docs.items():
            p_lbl = "CONTRADICT" if p_info["label"] == "REFUTE" else p_info["label"]
            p_sents = set(p_info.get("sentences", []))

            if did in gold_docs:
                g_groups = gold_docs[did]
                g_lbl = "CONTRADICT" if g_groups[0]["label"] == "REFUTE" else g_groups[0]["label"]
                if p_lbl == g_lbl:
                    abs_only_tp += 1
                    if any(set(g["sentences"]).issubset(p_sents) for g in g_groups):
                        abs_rat_tp += 1

            for s in p_sents:
                sent_sel_pred.add((cid, did, s))
                sent_lbl_pred.add((cid, did, s, p_lbl))

        for did, g_groups in gold_docs.items():
            g_lbl = "CONTRADICT" if g_groups[0]["label"] == "REFUTE" else g_groups[0]["label"]
            for g in g_groups:
                for s in g["sentences"]:
                    sent_sel_gold.add((cid, did, s))
                    sent_lbl_gold.add((cid, did, s, g_lbl))

    return {
        "abstract_label_only": prf(
            abs_only_tp, total_pred_docs - abs_only_tp, total_gold_docs - abs_only_tp
        ),
        "abstract_rationalized": prf(
            abs_rat_tp, total_pred_docs - abs_rat_tp, total_gold_docs - abs_rat_tp
        ),
        "sentence_selection": prf(
            len(sent_sel_gold & sent_sel_pred),
            len(sent_sel_pred - sent_sel_gold),
            len(sent_sel_gold - sent_sel_pred),
        ),
        "sentence_label": prf(
            len(sent_lbl_gold & sent_lbl_pred),
            len(sent_lbl_pred - sent_lbl_gold),
            len(sent_lbl_gold - sent_lbl_pred),
        ),
    }


def main():
    gold_claims = load_jsonl(os.path.join(DATA_DIR, "claims_dev.jsonl"))
    dev_stage2 = load_json(os.path.join(OUT_DIR, "stage2_dev.json"))

    nli_rat_path = os.path.join(OUT_DIR, "preds_deberta_rationale.jsonl")
    nli_abs_path = os.path.join(OUT_DIR, "preds_deberta_full_abstract.jsonl")
    run_deberta_nli(dev_stage2, nli_rat_path, mode="rationale", top_k=5)
    run_deberta_nli(dev_stage2, nli_abs_path, mode="full_abstract", top_k=5)

    systems = [
        ("DeBERTa-v3 Zero-Shot (Full Abstract)", nli_abs_path),
        ("DeBERTa-v3 Zero-Shot (Stage 2 S_hat)", nli_rat_path),
        ("Ours: Hybrid + SciBERT-FT (k=5)", os.path.join(OUT_DIR, "preds_scibert_k5.jsonl")),
        ("Ours: Hybrid + DeBERTa-FT (k=3)", os.path.join(OUT_DIR, "preds_pipeline_k3.jsonl")),
        ("Ours: Hybrid + DeBERTa-FT (k=5, Main)", os.path.join(OUT_DIR, "preds_pipeline_k5.jsonl")),
        ("Ablation: Full Abstract (No Stage 2)", os.path.join(OUT_DIR, "preds_full_abstract.jsonl")),
        ("Ablation: Oracle Rationales (Upper Bound)", os.path.join(OUT_DIR, "preds_oracle_rationale.jsonl")),
    ]

    mv_path = os.path.join(OUT_DIR, "preds_multivers.jsonl")
    if False and maybe_run_multivers(mv_path):
        systems.insert(2, ("MultiVerS (Supervised SciFact)", mv_path))

    all_results = {}

    print("\n=== Table A: 3-Class Claim-Level Performance on Dev (N=300, 95% Bootstrap CI) ===")
    h1 = f"{'System':<41} | {'Acc':>6} | {'Macro-F1 (95% CI)':<21} | {'SUP':>5} | {'CON':>5} | {'NEI':>5}"
    print(h1)
    print("-" * len(h1))

    for name, path in systems:
        c_res = eval_claim_level_with_bootstrap(gold_claims, path)
        s_res = eval_scifact_official(gold_claims, path)
        all_results[name] = {"claim_level": c_res, "scifact_official": s_res}

        m_f1 = c_res["macro_f1"]
        lo, hi = c_res["macro_f1_ci"]
        sup = c_res["per_class_f1"]["SUPPORT"]["f1"]
        con = c_res["per_class_f1"]["CONTRADICT"]["f1"]
        nei = c_res["per_class_f1"]["NOT ENOUGH INFO"]["f1"]
        print(
            f"{name:<41} | {c_res['accuracy']:>6.3f} | "
            f"{m_f1:.3f} [{lo:.3f}, {hi:.3f}] | {sup:>5.3f} | {con:>5.3f} | {nei:>5.3f}"
        )

    print("\n=== Table B: Official SciFact End-to-End F1 Metrics on Dev (N=300) ===")
    h2 = f"{'System':<41} | {'Abs-Only':>8} | {'Abs-Rat':>8} | {'Sent-Sel':>8} | {'Sent-Lbl':>8}"
    print(h2)
    print("-" * len(h2))
    for name, _ in systems:
        s = all_results[name]["scifact_official"]
        print(
            f"{name:<41} | "
            f"{s['abstract_label_only']['f1']:>8.3f} | "
            f"{s['abstract_rationalized']['f1']:>8.3f} | "
            f"{s['sentence_selection']['f1']:>8.3f} | "
            f"{s['sentence_label']['f1']:>8.3f}"
        )

    final_path = os.path.join(OUT_DIR, "final_results.json")
    with open(final_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved complete results to {final_path}")


if __name__ == "__main__":
    main()

import json
import os
import re
from collections import defaultdict

import numpy as np
import streamlit as st
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(page_title="Scientific Fact-Checker", layout="centered")

DATA_DIR = "data"
MINILM_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAT_MODEL_DIR = "models/scibert_rationale"
STANCE_MODEL_DIR = "models/deberta_stance"


def tokenize_normalized(text: str):
    text = text.lower()
    text = re.sub(r"(?<=[a-z0-9])[-/](?=[a-z0-9])", "", text)
    return re.findall(r"[a-z0-9]+", text)


def make_sliding_chunks(doc: dict, tokenizer, max_tokens: int = 240, stride: int = 120):
    title = doc["title"].strip()
    full_text = f"{title}. {' '.join(doc['abstract'])}"
    token_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return [full_text]

    chunks = []
    for start in range(0, len(token_ids), stride):
        window = token_ids[start : start + max_tokens]
        chunk_text = tokenizer.decode(window, skip_special_tokens=True)
        if start > 0:
            chunk_text = f"{title}. {chunk_text}"
        chunks.append(chunk_text)
        if start + max_tokens >= len(token_ids):
            break
    return chunks


@st.cache_resource(show_spinner="Loading retrieval index and fine-tuned models...")
def load_pipeline():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    corpus = {}
    with open(os.path.join(DATA_DIR, "corpus.jsonl"), "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[int(doc["doc_id"])] = doc
    corpus_list = list(corpus.values())
    doc_ids = [int(d["doc_id"]) for d in corpus_list]

    dev_claims = []
    dev_path = os.path.join(DATA_DIR, "claims_dev.jsonl")
    if os.path.exists(dev_path):
        with open(dev_path, "r", encoding="utf-8") as f:
            dev_claims = [json.loads(line) for line in f]

    # Stage 1: Normalized BM25 + Chunked MiniLM
    norm_docs = [
        tokenize_normalized(f"{d['title']} {' '.join(d['abstract'])}")
        for d in corpus_list
    ]
    bm25_norm = BM25Okapi(norm_docs)

    bi_encoder = SentenceTransformer(MINILM_NAME, device=str(device))
    chunk_texts, chunk_doc_ids = [], []
    for doc in corpus_list:
        did = int(doc["doc_id"])
        for ch in make_sliding_chunks(doc, bi_encoder.tokenizer):
            chunk_texts.append(ch)
            chunk_doc_ids.append(did)

    chunk_embs = bi_encoder.encode(
        chunk_texts,
        batch_size=128,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    chunk_doc_ids = np.array(chunk_doc_ids, dtype=np.int64)

    # Stage 2: SciBERT Rationale Selector
    rat_tok = AutoTokenizer.from_pretrained(RAT_MODEL_DIR)
    rat_model = AutoModelForSequenceClassification.from_pretrained(RAT_MODEL_DIR).to(device)
    rat_model.eval()

    # Stage 3: Fine-Tuned DeBERTa-v3 Verifier
    stance_tok = AutoTokenizer.from_pretrained(STANCE_MODEL_DIR)
    stance_model = (
        AutoModelForSequenceClassification.from_pretrained(STANCE_MODEL_DIR)
        .float()
        .to(device)
    )
    stance_model.eval()

    l2id = {k.lower(): int(v) for k, v in stance_model.config.label2id.items()}
    nli_indices = {
        "SUPPORT": l2id["entailment"],
        "CONTRADICT": l2id["contradiction"],
        "NOT ENOUGH INFO": l2id["neutral"],
    }

    return {
        "device": device,
        "corpus": corpus,
        "doc_ids": doc_ids,
        "dev_claims": dev_claims,
        "bm25_norm": bm25_norm,
        "bi_encoder": bi_encoder,
        "chunk_embs": chunk_embs,
        "chunk_doc_ids": chunk_doc_ids,
        "rat_tok": rat_tok,
        "rat_model": rat_model,
        "stance_tok": stance_tok,
        "stance_model": stance_model,
        "nli_indices": nli_indices,
    }


@torch.no_grad()
def verify_claim(claim: str, assets: dict, top_k: int, tau_rat: float, tau_conf: float):
    device = assets["device"]
    corpus = assets["corpus"]
    doc_ids = assets["doc_ids"]

    # Stage 1: Hybrid Retrieval + RRF (k=60)
    s_norm = assets["bm25_norm"].get_scores(tokenize_normalized(claim))
    r_norm = [doc_ids[i] for i in np.argsort(-s_norm)[:100]]

    c_emb = assets["bi_encoder"].encode(
        [claim], normalize_embeddings=True, convert_to_numpy=True
    )[0]
    sims = assets["chunk_embs"] @ c_emb
    best_sim = defaultdict(lambda: -1e9)
    for did, sim in zip(assets["chunk_doc_ids"], sims):
        if sim > best_sim[int(did)]:
            best_sim[int(did)] = float(sim)
    r_chunk = [
        did for did, _ in sorted(best_sim.items(), key=lambda x: x[1], reverse=True)[:100]
    ]

    rrf_scores = defaultdict(float)
    for ranking in (r_norm, r_chunk):
        for rank, did in enumerate(ranking, start=1):
            rrf_scores[did] += 1.0 / (60 + rank)
    top_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    # Stage 2 & Stage 3
    candidates = []
    non_nei = []

    for did, rrf_sc in top_docs:
        doc = corpus[did]
        sents = doc["abstract"]

        enc_rat = assets["rat_tok"](
            [claim] * len(sents),
            sents,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        probs = torch.sigmoid(assets["rat_model"](**enc_rat).logits.squeeze(-1)).cpu().numpy()
        if probs.ndim == 0:
            probs = np.array([float(probs)])

        ranked_sents = sorted(enumerate(probs.tolist()), key=lambda x: x[1], reverse=True)
        selected_ids = sorted([idx for idx, p in ranked_sents if p >= tau_rat][:3])

        if selected_ids:
            premise = " ".join(sents[i] for i in selected_ids)
            enc_st = assets["stance_tok"](
                [premise],
                [claim],
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            ).to(device)
            raw_p = torch.softmax(assets["stance_model"](**enc_st).logits, dim=-1).cpu().numpy()[0]
            class_probs = {lbl: float(raw_p[idx]) for lbl, idx in assets["nli_indices"].items()}
            doc_label = max(class_probs, key=class_probs.get)
            doc_conf = class_probs[doc_label]
            if doc_label != "NOT ENOUGH INFO" and doc_conf >= tau_conf:
                non_nei.append((did, selected_ids, doc_label, doc_conf))
        else:
            class_probs = {"SUPPORT": 0.0, "CONTRADICT": 0.0, "NOT ENOUGH INFO": 1.0}
            doc_label = "NOT ENOUGH INFO"
            doc_conf = 1.0

        candidates.append(
            {
                "doc_id": did,
                "title": doc["title"],
                "rrf_score": rrf_sc,
                "sentences": sents,
                "sent_probs": probs.tolist(),
                "selected_ids": selected_ids,
                "doc_label": doc_label,
                "doc_conf": doc_conf,
            }
        )

    if not non_nei:
        return {"label": "NOT ENOUGH INFO", "confidence": 1.0, "doc_id": None, "sent_ids": []}, candidates

    best_did, best_sids, best_lbl, best_conf = max(non_nei, key=lambda x: x[3])
    return {
        "label": best_lbl,
        "confidence": best_conf,
        "doc_id": best_did,
        "sent_ids": best_sids,
    }, candidates


def main():
    st.title("Scientific Fact-Checker")
    st.caption("Hybrid Retrieval → SciBERT Rationale Selection → DeBERTa-v3 Stance Verification")

    if not os.path.exists(RAT_MODEL_DIR) or not os.path.exists(STANCE_MODEL_DIR):
        st.error(
            f"Checkpoints not found in `{RAT_MODEL_DIR}` and `{STANCE_MODEL_DIR}`. "
            "Copy your trained models from Google Drive into `models/` to run live inference."
        )
        st.stop()

    assets = load_pipeline()

    # Sample claim picker
    presets = {
        "Custom claim": "",
        "Claim 1088 (Bcl2 notation test)": "Bcl2 overexpression promotes cell survival in lymphoid cells.",
    }
    for c in assets["dev_claims"][:10]:
        ev = c.get("evidence", {})
        gold = "NEI" if not ev else next(iter({g["label"] for gs in ev.values() for g in gs}))
        presets[f"Dev #{c['id']} ({gold}): {c['claim'][:65]}..."] = c["claim"]

    choice = st.selectbox("Sample claims", list(presets.keys()))
    default_claim = presets[choice] or "Vitamin D supplementation reduces the risk of acute respiratory tract infections."
    claim = st.text_area("Claim", value=default_claim, height=80)

    with st.expander("Pipeline parameters"):
        col_a, col_b, col_c = st.columns(3)
        top_k = col_a.number_input("Top-k docs", min_value=1, max_value=10, value=5)
        tau_rat = col_b.slider("Rationale τ", 0.30, 0.95, 0.85, 0.05)
        tau_conf = col_c.slider("Confidence cutoff", 0.30, 0.90, 0.65, 0.05)

    if st.button("Verify Claim", type="primary", use_container_width=True):
        if not claim.strip():
            st.warning("Enter a claim first.")
            st.stop()

        verdict, candidates = verify_claim(claim.strip(), assets, top_k, tau_rat, tau_conf)
        st.divider()

        lbl = verdict["label"]
        if lbl == "SUPPORT":
            st.success(f"**Verdict: SUPPORT** (Confidence: {verdict['confidence']:.1%})")
        elif lbl == "CONTRADICT":
            st.error(f"**Verdict: CONTRADICT** (Confidence: {verdict['confidence']:.1%})")
        else:
            st.info("**Verdict: NOT ENOUGH INFO**")

        # Show primary rationale sentences directly
        if verdict["doc_id"] is not None:
            primary = next(c for c in candidates if c["doc_id"] == verdict["doc_id"])
            st.markdown(f"**Primary Evidence:** `{primary['doc_id']}` — *{primary['title']}*")
            for sid in verdict["sent_ids"]:
                st.markdown(f"> **[S{sid} | p={primary['sent_probs'][sid]:.2f}]** {primary['sentences'][sid]}")

        # Top-k candidate abstracts
        st.subheader(f"Top-{top_k} Retrieved Abstracts")
        for rank, cand in enumerate(candidates, start=1):
            label_tag = f"{cand['doc_label']} ({cand['doc_conf']:.0%})" if cand["selected_ids"] else "No rationale ≥ τ"
            with st.expander(f"#{rank} · Doc {cand['doc_id']} · {cand['title']} — [{label_tag}]"):
                st.caption(f"RRF Score: {cand['rrf_score']:.4f}")
                for idx, (sent, prob) in enumerate(zip(cand["sentences"], cand["sent_probs"])):
                    if idx in cand["selected_ids"]:
                        st.markdown(f"- **[S{idx} · p={prob:.2f}] {sent}**")
                    else:
                        st.markdown(f"- *(S{idx} · p={prob:.2f})* {sent}")


if __name__ == "__main__":
    main()
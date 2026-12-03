import json
import os
import re
from collections import defaultdict
import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

DATA_DIR = "data"
OUT_DIR = "outputs"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_corpus(path):
    corpus = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            corpus[int(doc["doc_id"])] = doc
    return corpus


def load_claims(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tokenize_raw(text):
    return re.findall(r"\w+", text.lower())


def tokenize_normalized(text):
    # Collapses biomedical hyphen/slash variants: "BCL-2" -> "bcl2", "IL-6" -> "il6"
    text = text.lower()
    text = re.sub(r"(?<=[a-z0-9])[-/](?=[a-z0-9])", "", text)
    return re.findall(r"[a-z0-9]+", text)


def build_bm25_indexes(corpus_list):
    raw_docs = [
        tokenize_raw(f"{d['title']} {' '.join(d['abstract'])}") for d in corpus_list
    ]
    norm_docs = [
        tokenize_normalized(f"{d['title']} {' '.join(d['abstract'])}")
        for d in corpus_list
    ]
    return BM25Okapi(raw_docs), BM25Okapi(norm_docs)


def make_sliding_chunks(doc, tokenizer, max_tokens=240, stride=120):
    """Splits title + abstract into overlapping wordpiece chunks <= 256 tokens."""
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


def build_dense_embeddings(corpus_list, model):
    # 1. Truncated full-abstract embeddings (for truncation vs. chunking ablation)
    full_texts = [f"{d['title']}. {' '.join(d['abstract'])}" for d in corpus_list]
    trunc_embs = model.encode(
        full_texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    # 2. Sliding-window chunk embeddings (exact in-memory vector index)
    chunk_texts, chunk_doc_ids = [], []
    for doc in tqdm(corpus_list, desc="Chunking abstracts"):
        did = int(doc["doc_id"])
        for ch in make_sliding_chunks(doc, model.tokenizer):
            chunk_texts.append(ch)
            chunk_doc_ids.append(did)

    chunk_embs = model.encode(
        chunk_texts,
        batch_size=128,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    chunk_doc_ids = np.array(chunk_doc_ids, dtype=np.int64)
    print(f"Encoded {len(corpus_list)} abstracts into {len(chunk_texts)} chunks.")
    return trunc_embs, chunk_embs, chunk_doc_ids


def rank_dense_chunked(claim_emb, chunk_embs, chunk_doc_ids, top_n=100):
    # Exact cosine similarity across all chunks, max-pooled per abstract
    sims = chunk_embs @ claim_emb
    best_sim = defaultdict(lambda: -1e9)
    for did, sim in zip(chunk_doc_ids, sims):
        if sim > best_sim[int(did)]:
            best_sim[int(did)] = float(sim)
    ranked = sorted(best_sim.items(), key=lambda x: x[1], reverse=True)
    return [did for did, _ in ranked[:top_n]]


def rrf_fuse(rankings_list, k_rrf=60, top_n=10):
    rrf_scores = defaultdict(float)
    for ranking in rankings_list:
        for rank, doc_id in enumerate(ranking, start=1):
            rrf_scores[doc_id] += 1.0 / (k_rrf + rank)
    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
    return [(did, score) for did, score in fused[:top_n]]


def evaluate_retrieval(claims, predictions, ks=(1, 3, 5, 10)):
    ev_claims = [c for c in claims if len(c.get("evidence", {})) > 0]
    any_hits = {k: 0 for k in ks}
    all_hits = {k: 0 for k in ks}
    mrr_sum = 0.0

    for c in ev_claims:
        gold = {int(did) for did in c["evidence"].keys()}
        ranked = predictions[c["id"]]

        for idx, did in enumerate(ranked, start=1):
            if did in gold:
                mrr_sum += 1.0 / idx
                break

        for k in ks:
            top_k = set(ranked[:k])
            if len(gold & top_k) > 0:
                any_hits[k] += 1
            if gold.issubset(top_k):
                all_hits[k] += 1

    n = len(ev_claims)
    return {
        "N": n,
        "MRR": mrr_sum / n,
        **{f"Any@{k}": any_hits[k] / n for k in ks},
        **{f"All@{k}": all_hits[k] / n for k in ks},
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running Stage 1 on device: {device}")

    corpus_dict = load_corpus(os.path.join(DATA_DIR, "corpus.jsonl"))
    corpus_list = list(corpus_dict.values())
    doc_ids = [int(d["doc_id"]) for d in corpus_list]

    train_claims = load_claims(os.path.join(DATA_DIR, "claims_train.jsonl"))
    dev_claims = load_claims(os.path.join(DATA_DIR, "claims_dev.jsonl"))

    print("Building raw and normalized BM25 indexes...")
    bm25_raw, bm25_norm = build_bm25_indexes(corpus_list)

    print(f"Loading dense bi-encoder: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device=device)
    trunc_embs, chunk_embs, chunk_doc_ids = build_dense_embeddings(corpus_list, model)

    def retrieve_split(claims, desc):
        claim_embs = model.encode(
            [c["claim"] for c in claims],
            batch_size=128,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        results = {
            "bm25_raw": {},
            "bm25_norm": {},
            "dense_trunc": {},
            "dense_chunk": {},
            "hybrid_rrf": {},
            "hybrid_rrf_scores": {},
        }
        for c, c_emb in tqdm(zip(claims, claim_embs), total=len(claims), desc=desc):
            cid = c["id"]

            s_raw = bm25_raw.get_scores(tokenize_raw(c["claim"]))
            r_raw = [doc_ids[i] for i in np.argsort(-s_raw)[:100]]

            s_norm = bm25_norm.get_scores(tokenize_normalized(c["claim"]))
            r_norm = [doc_ids[i] for i in np.argsort(-s_norm)[:100]]

            s_trunc = trunc_embs @ c_emb
            r_trunc = [doc_ids[i] for i in np.argsort(-s_trunc)[:100]]

            r_chunk = rank_dense_chunked(c_emb, chunk_embs, chunk_doc_ids, top_n=100)
            fused = rrf_fuse([r_norm, r_chunk], k_rrf=60, top_n=10)

            results["bm25_raw"][cid] = r_raw[:10]
            results["bm25_norm"][cid] = r_norm[:10]
            results["dense_trunc"][cid] = r_trunc[:10]
            results["dense_chunk"][cid] = r_chunk[:10]
            results["hybrid_rrf"][cid] = [did for did, _ in fused]
            results["hybrid_rrf_scores"][cid] = [
                {"doc_id": did, "rrf_score": round(sc, 6)} for did, sc in fused
            ]
        return results

    dev_preds = retrieve_split(dev_claims, "Retrieving dev")
    train_preds = retrieve_split(train_claims, "Retrieving train")

    # Print formatted results table for Paper Section 5
    print("\n=== Stage 1 Dev Retrieval Results (N=188 evidence claims) ===")
    header = f"{'Method':<14} | {'Any@1':>6} | {'Any@3':>6} | {'Any@5':>6} | {'Any@10':>6} | {'All@5':>6} | {'MRR':>6}"
    print(header)
    print("-" * len(header))
    summary = {}
    for name in ["bm25_raw", "bm25_norm", "dense_trunc", "dense_chunk", "hybrid_rrf"]:
        m = evaluate_retrieval(dev_claims, dev_preds[name])
        summary[name] = m
        print(
            f"{name:<14} | {m['Any@1']:>6.3f} | {m['Any@3']:>6.3f} | "
            f"{m['Any@5']:>6.3f} | {m['Any@10']:>6.3f} | {m['All@5']:>6.3f} | {m['MRR']:>6.3f}"
        )

    # Check EDA failure cases (Claim 239 & Claim 1088)
    print("\n=== EDA Failure Case Diagnostics ===")
    for target_id in [239, 1088]:
        c = next((x for x in dev_claims if x["id"] == target_id), None)
        if c:
            gold = int(list(c["evidence"].keys())[0])
            ranks = {}
            for m_name in ["bm25_raw", "bm25_norm", "dense_chunk", "hybrid_rrf"]:
                top10 = dev_preds[m_name][target_id]
                ranks[m_name] = top10.index(gold) + 1 if gold in top10 else ">10"
            print(f"Claim {target_id} (gold={gold}): {ranks}")

    with open(os.path.join(OUT_DIR, "stage1_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    for split_name, claims, preds in [
        ("dev", dev_claims, dev_preds),
        ("train", train_claims, train_preds),
    ]:
        out_path = os.path.join(OUT_DIR, f"stage1_{split_name}.json")
        payload = [
            {
                "id": c["id"],
                "claim": c["claim"],
                "retrieved_doc_ids": preds["hybrid_rrf"][c["id"]],
                "retrieved_ranked": preds["hybrid_rrf_scores"][c["id"]],
                "evidence": c.get("evidence", {}),
                "cited_doc_ids": c.get("cited_doc_ids", []),
            }
            for c in claims
        ]
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

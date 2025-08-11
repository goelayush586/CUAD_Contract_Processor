#!/usr/bin/env python3
import os
import re
import json
from pathlib import Path
from transformers import pipeline
from sentence_transformers import SentenceTransformer, util
import torch

# -----------------------------
# CONFIG
# -----------------------------
BASE_DATA_DIR = Path(r"C:\Users\Ayush Goel\Documents\Assignment\data")  # parent with year folders
SUBSET_SIZE = 50
OUTPUT_FILE = "results.json"

# Use lighter models and force CPU
SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"   # smaller summarizer
QA_MODEL = "deepset/roberta-base-squad2"             # QA model (relatively small)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"                 # semantic search

# Chunk sizes (characters) — tuned for safety on CPU
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

# -----------------------------
# HELPERS
# -----------------------------
def extract_text_from_txt(txt_path: Path) -> str:
    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception as e:
        print(f"Failed to read {txt_path}: {e}")
        return ""

def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(text: str, max_chars: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    if not text:
        return []
    chunks = []
    start = 0
    L = len(text)
    while start < L:
        end = min(L, start + max_chars)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if start >= L:
            break
    return chunks

def create_pipeline_with_fallback(task, model_name):
    """
    Try to create pipeline on GPU (device=0).
    If fails, fallback to CPU (device=-1).
    """
    try:
        print(f"Trying to load {task} pipeline on GPU...")
        return pipeline(task, model=model_name, device=0)
    except Exception as e:
        print(f"GPU load failed: {e}\nFalling back to CPU...")
        return pipeline(task, model=model_name, device=-1)

def run_pipeline_with_fallback(p, **kwargs):
    """
    Run the pipeline call, fallback from GPU to CPU on CUDA error.
    """
    try:
        return p(**kwargs)
    except Exception as e:
        # Check for CUDA related errors or OOM
        if "CUDA" in str(e) or "cuda" in str(e).lower() or isinstance(e, RuntimeError):
            print(f"CUDA error during pipeline call: {e}\nRetrying on CPU...")
            # Recreate pipeline on CPU and retry once
            task = p.task
            model_name = p.model.name_or_path
            p_cpu = pipeline(task, model=model_name, device=-1)
            return p_cpu(**kwargs)
        else:
            raise e

def qa_over_chunks(qa_pipeline, text: str, question: str):
    """Run QA per chunk and return top-scoring non-empty answer (score used if provided)."""
    best_answer = ""
    best_score = -1.0
    chunks = chunk_text(text)
    if not chunks:
        return ""
    for c in chunks:
        try:
            out = run_pipeline_with_fallback(qa_pipeline, question=question, context=c)
            cand = out[0] if isinstance(out, list) and len(out) > 0 else out
            answer = cand.get("answer") if isinstance(cand, dict) else None
            score = float(cand.get("score", 0.0)) if isinstance(cand, dict) and "score" in cand else 0.0
            if answer and answer.strip():
                if score > best_score or (abs(score - best_score) < 1e-6 and len(answer) > len(best_answer)):
                    best_answer = answer.strip()
                    best_score = score
        except Exception:
            continue
    return best_answer

def summarize_with_chunks(summarizer, text: str):
    """Summarize by chunking then synthesizing into final short summary."""
    chunks = chunk_text(text, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    if not chunks:
        return ""
    partial_summaries = []
    for c in chunks:
        try:
            out = run_pipeline_with_fallback(summarizer, c, max_length=150, min_length=40, do_sample=False)
            summary_text = out[0]["summary_text"] if isinstance(out, list) else out.get("summary_text", "")
            partial_summaries.append(summary_text)
        except Exception:
            partial_summaries.append(c[:500].strip())
    combined = " ".join(partial_summaries)
    try:
        final = run_pipeline_with_fallback(summarizer, combined, max_length=200, min_length=80, do_sample=False)
        final_text = final[0]["summary_text"] if isinstance(final, list) else final.get("summary_text", "")
        words = final_text.split()
        if len(words) > 160:
            final_text = " ".join(words[:160]) + "..."
        return final_text
    except Exception:
        joined = " ".join(partial_summaries)
        return (joined[:1200] + "...") if len(joined) > 1200 else joined

def semantic_query(emb_model, texts, query, top_k=1):
    if not texts:
        return "", 0.0
    try:
        embs = emb_model.encode(texts, convert_to_tensor=True)
        q_emb = emb_model.encode(query, convert_to_tensor=True)
        scores = util.pytorch_cos_sim(q_emb, embs)[0]
        topk = scores.topk(min(top_k, len(texts)))
        idx = int(topk.indices[0])
        score = float(topk.values[0])
        return texts[idx], score
    except Exception:
        return texts[0], 0.0

# -----------------------------
# MAIN PIPELINE
# -----------------------------
def main():
    all_txt = list(BASE_DATA_DIR.rglob("*.txt"))
    if not all_txt:
        print(f"No .txt files found under {BASE_DATA_DIR}")
        return
    txt_files = all_txt[:SUBSET_SIZE]
    print(f"Found {len(all_txt)} .txt files, processing {len(txt_files)} (subset).")

    summarizer = create_pipeline_with_fallback("summarization", SUMMARIZER_MODEL)
    qa_pipeline = create_pipeline_with_fallback("question-answering", QA_MODEL)
    embedder = SentenceTransformer(EMBEDDING_MODEL)  # embeddings usually CPU/GPU agnostic

    results = []
    for i, txt_path in enumerate(txt_files, start=1):
        print(f"[{i}/{len(txt_files)}] {txt_path}")
        raw = extract_text_from_txt(txt_path)
        text = normalize_text(raw)
        if not text:
            print("  empty text, skipping")
            continue

        termination = qa_over_chunks(qa_pipeline, text, "What are the termination conditions?")
        confidentiality = qa_over_chunks(qa_pipeline, text, "What are the confidentiality clauses?")
        liability = qa_over_chunks(qa_pipeline, text, "What are the liability or limitation of liability clauses?")

        summary = summarize_with_chunks(summarizer, text)

        clauses_list = [c for c in [termination, confidentiality, liability] if c]
        best_conf, conf_score = semantic_query(embedder, clauses_list, "confidentiality clause", top_k=1)

        results.append({
            "contract_id": txt_path.stem,
            "summary": summary,
            "termination_clause": termination,
            "confidentiality_clause": confidentiality,
            "liability_clause": liability,
            "best_conf_clause_by_semantic_search": best_conf,
            "semantic_search_score": conf_score
        })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Done — results written to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()

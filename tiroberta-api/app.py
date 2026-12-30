import os
from contextlib import asynccontextmanager
from typing import List, Optional, Union

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForMaskedLM, AutoTokenizer

MODEL_ID = os.getenv("MODEL_ID", "fgaim/tiroberta-base")
REQUESTED_DEVICE = os.getenv("DEVICE", "cpu")
DEFAULT_EDIT_COST_WEIGHT = float(os.getenv("EDIT_COST_WEIGHT", "1.5"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
MAX_CONTEXT_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "128"))
MAX_SUBWORD_MASKS_PER_CAND = int(os.getenv("MAX_SUBWORD_MASKS_PER_CAND", "4"))
TORCH_NUM_THREADS = int(os.getenv("TORCH_NUM_THREADS", "2"))
QUANTIZE_CPU = os.getenv("QUANTIZE_CPU", "true").lower() in ("1", "true", "yes", "on")


def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return requested


DEVICE = resolve_device(REQUESTED_DEVICE)
state: dict = {"tokenizer": None, "model": None, "max_content_tokens": 126}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if DEVICE == "cpu" and TORCH_NUM_THREADS > 0:
        try:
            torch.set_num_threads(TORCH_NUM_THREADS)
            torch.set_num_interop_threads(1)
        except Exception:
            pass

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_ID)
    model.to(DEVICE)
    model.eval()

    if DEVICE == "cpu" and QUANTIZE_CPU:
        try:
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
        except Exception:
            pass

    max_pos = getattr(model.config, "max_position_embeddings", 512)
    # RoBERTa reserves position IDs 0..padding_idx+1; keep a safe margin for <s> and </s>.
    model_max_len = min(getattr(tokenizer, "model_max_length", 512), max_pos, max(16, MAX_CONTEXT_TOKENS))
    if model_max_len > 512:
        model_max_len = 512

    state["tokenizer"] = tokenizer
    state["model"] = model
    state["max_content_tokens"] = max(16, model_max_len - 2)
    yield
    state.clear()


app = FastAPI(title="TiRoBERTa Contextual Reranker API", lifespan=lifespan)


class CandidateInput(BaseModel):
    word: str
    edit_cost: float = Field(default=0.0, ge=0.0)


class RankItem(BaseModel):
    left_context: str = ""
    right_context: str = ""
    candidates: List[Union[str, CandidateInput]] = Field(default_factory=list)
    edit_cost_weight: Optional[float] = Field(default=None, ge=0.0)
    mask_top_k: int = Field(default=0, ge=0, le=20)


class RankRequest(BaseModel):
    items: List[RankItem] = Field(default_factory=list)


class RankedCandidate(BaseModel):
    word: str
    mlm_score: float
    edit_cost: float
    combined_score: float


class MaskCandidate(BaseModel):
    word: str
    mlm_score: float


class RankItemResult(BaseModel):
    suggestions: List[RankedCandidate]
    mask_predictions: List[MaskCandidate] = Field(default_factory=list)


class RankResponse(BaseModel):
    model: str
    device: str
    results: List[RankItemResult]


class FillMaskRequest(BaseModel):
    text: str
    top_k: int = Field(default=5, ge=1, le=20)


def _trim_contexts(
    left_ids: List[int],
    cand_len: int,
    right_ids: List[int],
    max_content_tokens: int,
) -> tuple[List[int], List[int]]:
    """Keep tokens closest to the target slot so total length fits the model limit."""
    budget = max_content_tokens - cand_len
    if budget <= 0:
        return [], []
    if len(left_ids) + len(right_ids) <= budget:
        return left_ids, right_ids

    left_budget = budget // 2
    right_budget = budget - left_budget
    if len(left_ids) < left_budget:
        right_budget = min(len(right_ids), budget - len(left_ids))
    elif len(right_ids) < right_budget:
        left_budget = min(len(left_ids), budget - len(right_ids))

    trimmed_left = left_ids[-left_budget:] if left_budget > 0 else []
    trimmed_right = right_ids[:right_budget] if right_budget > 0 else []
    return trimmed_left, trimmed_right


def _score_masked_sequences(
    sequences: List[List[int]],
    mask_positions: List[int],
    target_ids: List[int],
) -> List[float]:
    """Run batched forward passes over padded masked sequences and return token log-probs."""
    tokenizer = state["tokenizer"]
    model = state["model"]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    log_probs_out: List[float] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), MAX_BATCH_SIZE):
            batch_seqs = sequences[start : start + MAX_BATCH_SIZE]
            batch_pos = mask_positions[start : start + MAX_BATCH_SIZE]
            batch_targets = target_ids[start : start + MAX_BATCH_SIZE]

            max_len = max(len(s) for s in batch_seqs)
            padded = [s + [pad_id] * (max_len - len(s)) for s in batch_seqs]
            attn_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in batch_seqs]

            input_ids = torch.tensor(padded, dtype=torch.long, device=DEVICE)
            attention_mask = torch.tensor(attn_mask, dtype=torch.long, device=DEVICE)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            row_idx = torch.arange(len(batch_seqs), device=DEVICE)
            pos_idx = torch.tensor(batch_pos, dtype=torch.long, device=DEVICE)
            slot_logits = logits[row_idx, pos_idx]
            slot_log_probs = F.log_softmax(slot_logits, dim=-1)

            target_tensor = torch.tensor(batch_targets, dtype=torch.long, device=DEVICE)
            chosen = slot_log_probs[row_idx, target_tensor]
            log_probs_out.extend(chosen.tolist())

    return log_probs_out


def _predict_mask_top_k_batch(
    mask_jobs: List[tuple],
) -> List[List[MaskCandidate]]:
    """Predict top_k fill-mask candidates in batched forward passes across all requesting items."""
    if not mask_jobs:
        return []
    tokenizer = state["tokenizer"]
    model = state["model"]
    max_content_tokens = state["max_content_tokens"]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1

    seqs: List[List[int]] = []
    mask_positions: List[int] = []
    top_ks: List[int] = []
    for left_ids, right_ids, top_k in mask_jobs:
        t_left, t_right = _trim_contexts(left_ids, 1, right_ids, max_content_tokens)
        seqs.append([tokenizer.bos_token_id] + t_left + [tokenizer.mask_token_id] + t_right + [tokenizer.eos_token_id])
        mask_positions.append(1 + len(t_left))
        top_ks.append(top_k)

    results: List[List[MaskCandidate]] = []
    with torch.inference_mode():
        for start in range(0, len(seqs), MAX_BATCH_SIZE):
            b_seqs = seqs[start : start + MAX_BATCH_SIZE]
            b_pos = mask_positions[start : start + MAX_BATCH_SIZE]
            b_k = top_ks[start : start + MAX_BATCH_SIZE]
            max_len = max(len(s) for s in b_seqs)
            padded = [s + [pad_id] * (max_len - len(s)) for s in b_seqs]
            attn = [[1] * len(s) + [0] * (max_len - len(s)) for s in b_seqs]

            input_ids = torch.tensor(padded, dtype=torch.long, device=DEVICE)
            attention_mask = torch.tensor(attn, dtype=torch.long, device=DEVICE)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            for row_i, (m_pos, k_req) in enumerate(zip(b_pos, b_k)):
                log_probs = F.log_softmax(logits[row_i, m_pos], dim=-1)
                top = torch.topk(log_probs, k=min(k_req * 3, log_probs.shape[-1]))
                preds: List[MaskCandidate] = []
                seen = set()
                for lp, tok_id in zip(top.values.tolist(), top.indices.tolist()):
                    word = tokenizer.decode([tok_id]).strip()
                    if not word or any(ch.isspace() for ch in word) or word in seen:
                        continue
                    if not all(0x1200 <= ord(ch) <= 0x135A for ch in word):
                        continue
                    seen.add(word)
                    preds.append(MaskCandidate(word=word, mlm_score=round(float(lp), 6)))
                    if len(preds) >= k_req:
                        break
                results.append(preds)
    return results


def _sample_subword_offsets(num_tokens: int) -> List[int]:
    """Select all subword positions up to MAX_SUBWORD_MASKS_PER_CAND, or evenly stride longer words."""
    if num_tokens <= MAX_SUBWORD_MASKS_PER_CAND or MAX_SUBWORD_MASKS_PER_CAND <= 0:
        return list(range(num_tokens))
    step = (num_tokens - 1) / max(1, MAX_SUBWORD_MASKS_PER_CAND - 1)
    return sorted({int(round(i * step)) for i in range(MAX_SUBWORD_MASKS_PER_CAND)})


def _rank_items_batch(items: List[RankItem]) -> List[RankItemResult]:
    tokenizer = state["tokenizer"]
    max_content_tokens = state["max_content_tokens"]
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    mask_id = tokenizer.mask_token_id

    prepared = []
    mask_jobs: List[tuple] = []
    mask_job_item_indices: List[int] = []

    sequences: List[List[int]] = []
    mask_positions: List[int] = []
    target_ids: List[int] = []

    for item_idx, item in enumerate(items):
        weight = item.edit_cost_weight if item.edit_cost_weight is not None else DEFAULT_EDIT_COST_WEIGHT
        normalized: List[CandidateInput] = [
            c if isinstance(c, CandidateInput) else CandidateInput(word=c)
            for c in item.candidates
        ]

        left_stripped = item.left_context.rstrip()
        right_stripped = item.right_context.lstrip()
        left_ids = tokenizer.encode(left_stripped, add_special_tokens=False) if left_stripped else []
        right_ids = tokenizer.encode(" " + right_stripped, add_special_tokens=False) if right_stripped else []

        if item.mask_top_k > 0:
            mask_jobs.append((left_ids, right_ids, item.mask_top_k))
            mask_job_item_indices.append(item_idx)

        cand_slices: List[Optional[tuple]] = []
        for cand in normalized:
            cand_text = (" " + cand.word) if left_stripped else cand.word
            cand_ids = tokenizer.encode(cand_text, add_special_tokens=False)
            if not cand_ids or len(cand_ids) > max_content_tokens:
                cand_slices.append(None)
                continue

            t_left, t_right = _trim_contexts(left_ids, len(cand_ids), right_ids, max_content_tokens)
            base_ids = [bos_id] + t_left + cand_ids + t_right + [eos_id]
            span_start = 1 + len(t_left)

            offsets = _sample_subword_offsets(len(cand_ids))
            seq_start_idx = len(sequences)
            for offset in offsets:
                masked = base_ids.copy()
                pos = span_start + offset
                masked[pos] = mask_id
                sequences.append(masked)
                mask_positions.append(pos)
                target_ids.append(cand_ids[offset])
            cand_slices.append((seq_start_idx, len(offsets)))

        prepared.append((normalized, weight, cand_slices))

    mask_preds_by_item: dict = {}
    if mask_jobs:
        for idx, preds in zip(mask_job_item_indices, _predict_mask_top_k_batch(mask_jobs)):
            mask_preds_by_item[idx] = preds

    token_log_probs = _score_masked_sequences(sequences, mask_positions, target_ids) if sequences else []

    out: List[RankItemResult] = []
    for item_idx, (normalized, weight, cand_slices) in enumerate(prepared):
        mask_preds = mask_preds_by_item.get(item_idx, [])
        if not normalized:
            out.append(RankItemResult(suggestions=[], mask_predictions=mask_preds))
            continue

        ranked: List[RankedCandidate] = []
        for cand, slice_info in zip(normalized, cand_slices):
            if slice_info is None:
                mlm_score = -1e9
            else:
                start_idx, count = slice_info
                mlm_score = sum(token_log_probs[start_idx : start_idx + count]) / count

            combined = mlm_score - (weight * cand.edit_cost)
            ranked.append(
                RankedCandidate(
                    word=cand.word,
                    mlm_score=round(mlm_score, 6),
                    edit_cost=cand.edit_cost,
                    combined_score=round(combined, 6),
                )
            )
        ranked.sort(key=lambda r: r.combined_score, reverse=True)
        out.append(RankItemResult(suggestions=ranked, mask_predictions=mask_preds))
    return out


@app.get("/health")
def health():
    loaded = state["model"] is not None and state["tokenizer"] is not None
    if not loaded:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ok", "model": MODEL_ID, "device": DEVICE}


@app.post("/rank-suggestions", response_model=RankResponse)
def rank_suggestions(req: RankRequest):
    if state["model"] is None or state["tokenizer"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    results = _rank_items_batch(req.items)
    return RankResponse(model=MODEL_ID, device=DEVICE, results=results)


@app.post("/fill-mask")
def fill_mask(req: FillMaskRequest):
    tokenizer = state["tokenizer"]
    model = state["model"]
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    mask_token = tokenizer.mask_token
    if mask_token not in req.text:
        raise HTTPException(status_code=400, detail=f"Input text must contain '{mask_token}'")

    inputs = tokenizer(req.text, return_tensors="pt", truncation=True, max_length=512).to(DEVICE)
    mask_positions = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero(as_tuple=True)[0]
    if len(mask_positions) == 0:
        raise HTTPException(status_code=400, detail=f"Could not locate '{mask_token}' after tokenization")

    with torch.inference_mode():
        logits = model(**inputs).logits

    first_pos = mask_positions[0].item()
    probs = F.softmax(logits[0, first_pos], dim=-1)
    top = torch.topk(probs, k=req.top_k)

    predictions = [
        {
            "token_str": tokenizer.decode([tok_id]).strip(),
            "token_id": int(tok_id),
            "score": round(float(prob), 6),
        }
        for prob, tok_id in zip(top.values.tolist(), top.indices.tolist())
    ]
    return {"model": MODEL_ID, "predictions": predictions}

"""Context-aware real-word / misplaced-word rule powered by TiRoBERTa."""

from typing import Dict, List, Optional, Set, Tuple

from ..nlp.geez import ETHIOPIC_WORD_RE
from ..nlp.reranker import TiRoBERTaReranker
from ..nlp.speller import TigrinyaDFASpeller, _geez_edit_distance
from .base import BaseRule, RuleContext, RuleMatch

# Closed-class words that should not be flagged as misplaced content-word typos
_SKIP_CLOSED_WORDS: Set[str] = {
    "ኣብ", "ናብ", "ካብ", "ናይ", "ምስ", "ከም", "ስለ", "እዩ", "እያ", "እዮም", "እየን", "እየ",
    "እቲ", "እታ", "እቶም", "እተን", "እዚ", "እዛ", "እዞም", "እዘን", "ንሱ", "ንሳ", "ንሶም", "ንሰን",
    "ኣነ", "ንሕና", "ንስኻ", "ንስኺ", "ግን", "ግና", "ወይ", "ከኣ", "ድማ", "እውን", "ጥራይ", "ኩሉ", "ኵሉ",
}
_MAX_SLOTS_PER_DOC = 16


class ContextConfusionRule(BaseRule):
    """Detects valid words that are misplaced/confused in sentence context using TiRoBERTa."""

    rule_id = "TI_CONTEXT_CONFUSION"
    description = "Context-aware detection for misplaced or confused valid Tigrinya words (TiRoBERTa)"
    category_id = "CONFUSED_WORDS"
    category_name = "Confused Words"
    issue_type = "misspelling"

    def __init__(self, speller: TigrinyaDFASpeller, reranker: Optional[TiRoBERTaReranker] = None):
        self.speller = speller
        self.reranker = reranker
        self.last_rerank_used: bool = False

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        self.last_rerank_used = False
        if not ctx.use_context or not self.reranker or not self.reranker.enabled:
            return []

        slots: List[Tuple[str, str, int, int, List[Tuple[str, float]]]] = []
        for sent in ctx.sentences:
            for tok in sent.words:
                w = tok.text
                if (
                    not tok.is_ethiopic_word
                    or tok.has_apostrophe
                    or len(w) < 3
                    or w in _SKIP_CLOSED_WORDS
                    or w in ctx.ignore_words
                    or not ETHIOPIC_WORD_RE.match(w)
                ):
                    continue
                # Only check words that are valid in DFA (misspellings are handled by MORFOLOGIK_RULE_TI)
                if not self.speller.in_dfa(w):
                    continue

                neighbors = self.speller._beam_suggest(w, max_cost=0.85, max_pops=2500, max_cands=6)
                close_alts = [(cand, cost) for cand, cost in neighbors.items() if cand != w and cost > 0.0]
                if not close_alts:
                    continue

                left_ctx = sent.text[: tok.start - sent.start]
                right_ctx = sent.text[tok.end - sent.start :]
                slots.append((w, left_ctx, tok.start, tok.end - tok.start, close_alts))
                if len(slots) >= _MAX_SLOTS_PER_DOC:
                    break
            if len(slots) >= _MAX_SLOTS_PER_DOC:
                break

        if not slots:
            return []

        # Re-extract right_context cleanly using full_text bounds
        payload_items: List[dict] = []
        for w, left_ctx, start, length, close_alts in slots:
            # Find sentence right context from ctx.sentences
            right_ctx = ""
            for sent in ctx.sentences:
                if sent.start <= start < sent.end:
                    right_ctx = sent.text[(start + length) - sent.start :]
                    break
            cands = [{"word": w, "edit_cost": 0.0}] + [
                {"word": alt, "edit_cost": round(float(cost), 4)} for alt, cost in close_alts
            ]
            payload_items.append(
                {
                    "left_context": left_ctx,
                    "right_context": right_ctx,
                    "candidates": cands,
                    "edit_cost_weight": self.reranker.edit_cost_weight,
                    "mask_top_k": 5,
                }
            )

        results = self.reranker.post_rank(payload_items)
        if not results:
            return []

        self.last_rerank_used = True
        matches: List[RuleMatch] = []
        for (w, _, start, length, _), res_obj in zip(slots, results):
            scores_by_word: Dict[str, Tuple[float, float]] = {}
            for s in res_obj.get("suggestions", []):
                if "word" in s and "mlm_score" in s and "combined_score" in s:
                    scores_by_word[s["word"]] = (float(s["mlm_score"]), float(s["combined_score"]))

            if w not in scores_by_word:
                continue
            orig_mlm, orig_comb = scores_by_word[w]

            # Include close valid mask predictions too
            for mp in res_obj.get("mask_predictions", []):
                mw = mp.get("word", "")
                if mw and mw != w and mw not in scores_by_word and self.speller.in_dfa(mw):
                    dist = _geez_edit_distance(w, mw)
                    if 0.0 < dist <= 1.25:
                        mlm = float(mp.get("mlm_score", -10.0))
                        comb = mlm - (self.reranker.edit_cost_weight * dist)
                        scores_by_word[mw] = (mlm, comb)

            best_alts: List[Tuple[str, float]] = []
            for alt, (alt_mlm, alt_comb) in scores_by_word.items():
                if alt == w:
                    continue
                if _geez_edit_distance(w, alt) <= 1.25 and (alt_mlm - orig_mlm) >= 4.0 and alt_comb > orig_comb + 2.0:
                    best_alts.append((alt, alt_comb))

            if best_alts:
                best_alts.sort(key=lambda kv: kv[1], reverse=True)
                sugs = [a for a, _ in best_alts[:5]]
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message=f"ኣብዚ ዓውደ-ጽሑፍ ኣብ ክንዲ '{w}' '{sugs[0]}' ዝበለጸ ክኸውን ይኽእል።",
                        short_message="ዓውደ-ጽሑፋዊ መኣረምታ",
                        offset=start,
                        length=length,
                        replacements=sugs,
                    )
                )
        return matches

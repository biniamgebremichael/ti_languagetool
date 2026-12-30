"""DFA-backed Tigrinya spell checker rule (MORFOLOGIK_RULE_TI equivalent)."""

from typing import List, Optional, Tuple

from ..nlp.clitics import ALLOWED_ENCLITICS, FULL_TO_ELIDED_PARTICLE, SPLIT_CONTRACTIONS, split_apostrophe_token
from ..nlp.geez import ETHIOPIC_WORD_RE, has_archaic_geez, normalize_geez
from ..nlp.reranker import RerankQuery, TiRoBERTaReranker
from ..nlp.speller import TigrinyaDFASpeller
from ..nlp.tagger import TigrinyaTagger
from .base import BaseRule, RuleContext, RuleMatch
from .word_boundary_rule import find_boundary_split


class TigrinyaSpellerRule(BaseRule):
    rule_id = "MORFOLOGIK_RULE_TI"
    description = "Tigrinya spell checker backed by ti_pyfoma compiled DFA"
    category_id = "TYPOS"
    category_name = "Possible Typo"
    issue_type = "misspelling"

    def __init__(
        self,
        speller: TigrinyaDFASpeller,
        reranker: Optional[TiRoBERTaReranker] = None,
        tagger: Optional[TigrinyaTagger] = None,
    ):
        self.speller = speller
        self.reranker = reranker
        self.tagger = tagger
        self.last_rerank_used: bool = False

    def check(self, ctx: RuleContext) -> List[RuleMatch]:
        self.last_rerank_used = False
        matches: List[RuleMatch] = []
        pending_rerank: List[Tuple[int, RerankQuery]] = []
        use_reranker = bool(ctx.use_context and self.reranker and self.reranker.enabled)
        # Fetch a wider candidate pool when contextual reranking is active so the LM can
        # promote contextually fitting words that ranked lower by edit-cost/frequency alone.
        fetch_limit = max(25, ctx.max_suggestions * 3) if use_reranker else ctx.max_suggestions

        for sent in ctx.sentences:
            for tok in sent.words:
                w = tok.text
                if not tok.is_ethiopic_word or len(w) < 2:
                    continue
                if w in ctx.ignore_words or normalize_geez(w) in ctx.ignore_words:
                    continue

                if tok.has_apostrophe:
                    parts = split_apostrophe_token(w)
                    if parts is None:
                        continue
                    left, tail = parts
                    # Split-required contractions and spaced enclitics are handled by TI_APOSTROPHE_CONTRACTION
                    if tail in SPLIT_CONTRACTIONS or (not left and tail in ALLOWED_ENCLITICS):
                        continue
                else:
                    if not ETHIOPIC_WORD_RE.match(w):
                        continue
                    # Un-elided particle attachments (e.g. ክሓቱእውን -> ክሓቱውን / ክሓቱ እውን)
                    unelided_handled = False
                    for full_p, elided_p in FULL_TO_ELIDED_PARTICLE.items():
                        if w != full_p and w.endswith(full_p):
                            base = w[: -len(full_p)]
                            if len(base) >= 2 and self.speller.in_dfa_or_clitic(base):
                                matches.append(
                                    RuleMatch(
                                        rule_id=self.rule_id,
                                        sub_id="UNELIDED_PARTICLE",
                                        rule_description=self.description,
                                        category_id=self.category_id,
                                        category_name=self.category_name,
                                        issue_type=self.issue_type,
                                        message=f"'{base}{elided_p}' (ወይ '{base} {full_p}') ተጠቐም፤ '{full_p}' ተላጊቡ ኣይጽሓፍን።",
                                        short_message="ቅኑዕ ጥብቆ",
                                        offset=tok.start,
                                        length=tok.end - tok.start,
                                        replacements=[f"{base}{elided_p}", f"{base} {full_p}"],
                                    )
                                )
                                unelided_handled = True
                                break
                    if unelided_handled:
                        continue

                if self.speller.in_dfa_or_clitic(w):
                    continue

                # Wrongly merged preposition+word tokens (e.g. ስለዝስመዓኒ) are handled by TI_WORD_BOUNDARY_SPLIT
                if (
                    not tok.has_apostrophe
                    and self.tagger is not None
                    and find_boundary_split(w, tok.pos_tags, self.speller, self.tagger) is not None
                ):
                    continue

                # If archaic Ge'ez variant normalizes to a valid word, let the dedicated
                # TI_ARCHAIC_GEEZ rule handle it when only archaic chars differ.
                norm = normalize_geez(w)
                if not tok.has_apostrophe and has_archaic_geez(w) and self.speller.in_dfa_or_clitic(norm):
                    continue

                cands_with_costs = self.speller.suggest_with_costs(
                    w,
                    max_suggestions=fetch_limit,
                    ignore_words=ctx.ignore_words,
                )
                match_idx = len(matches)
                matches.append(
                    RuleMatch(
                        rule_id=self.rule_id,
                        rule_description=self.description,
                        category_id=self.category_id,
                        category_name=self.category_name,
                        issue_type=self.issue_type,
                        message="ናይ ኣጸሓሕፋ ጌጋ ተረኺቡ።",
                        short_message="ናይ ኣጸሓሕፋ ጌጋ",
                        offset=tok.start,
                        length=tok.end - tok.start,
                        replacements=[cand for cand, _ in cands_with_costs[: ctx.max_suggestions]],
                    )
                )

                if use_reranker and (len(cands_with_costs) >= 1 or len(w) >= 2):
                    left_ctx = sent.text[: tok.start - sent.start]
                    right_ctx = sent.text[tok.end - sent.start :]
                    pending_rerank.append(
                        (
                            match_idx,
                            RerankQuery(
                                left_context=left_ctx,
                                right_context=right_ctx,
                                candidates=cands_with_costs,
                                target_word=w,
                            ),
                        )
                    )

        if pending_rerank and self.reranker:
            reranked = self.reranker.rerank_batch(
                [q for _, q in pending_rerank],
                is_valid_word=lambda cand: self.speller.is_correct(cand, ignore_words=ctx.ignore_words),
                mask_top_k=10,
            )
            if reranked:
                self.last_rerank_used = True
                for (match_idx, _), new_sugs in zip(pending_rerank, reranked):
                    matches[match_idx].replacements = new_sugs[: ctx.max_suggestions]

        return matches

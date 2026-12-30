"""Tests for Tigrinya tokenization, DFA speller, POS tagger, and all rule families."""

from pathlib import Path

import httpx
import pytest

from ti_languagetool.config import settings
from ti_languagetool.nlp.pipeline import TigrinyaPipeline
from ti_languagetool.nlp.reranker import TiRoBERTaReranker
from ti_languagetool.nlp.speller import TigrinyaDFASpeller
from ti_languagetool.nlp.tagger import TigrinyaTagger

DATA_DIR = settings.data_dir
HAS_SYNCED_DATA = (DATA_DIR / "dfa.pkl.gz").exists() and (DATA_DIR / "pos_lexicon.pkl.gz").exists()


@pytest.fixture(scope="module")
def pipeline() -> TigrinyaPipeline:
    if not HAS_SYNCED_DATA:
        pytest.skip("Synced DFA/POS data not present; run scripts/sync_dict.py")
    p = TigrinyaPipeline(DATA_DIR)
    p.warmup()
    return p


def _ids(matches):
    return [m.rule_id for m in matches]


def test_dfa_speller_valid_and_invalid(pipeline: TigrinyaPipeline):
    assert pipeline.speller.is_correct("ገበረ")
    assert pipeline.speller.is_correct("ደማሙ")
    assert pipeline.speller.is_correct("መጻሕፍቲ")
    assert pipeline.speller.is_correct("ወዲውን")
    # Proclitic + stem + enclitic licensed via DFA (ንዝርግሐ + ዝርግሐን)
    assert pipeline.speller.is_correct("ንዝርግሐን")
    assert pipeline.check("ንዝርግሐን።") == []

    assert not pipeline.speller.is_correct("ገብረረ")
    assert not pipeline.speller.is_correct("ድሙታት")
    assert not pipeline.speller.is_correct("ንድሙታትን")

    # Curated + broken-plural + clitic-wrapped suggestions AND acceptance after replacement
    assert pipeline.speller.suggest("ንድሙታትን")[0] == "ንደማሙን"
    assert pipeline.speller.is_correct("ንደማሙን")
    assert pipeline.check("ንደማሙን።") == []
    assert pipeline.speller.suggest("ድሙታት")[0] == "ደማሙ"
    assert pipeline.speller.suggest("መጽሓፍታት")[0] == "መጻሕፍቲ"
    assert pipeline.speller.is_correct("ንመጻሕፍትን") or pipeline.speller.is_correct("ንመጻሕፍቲ")
    assert pipeline.speller.is_correct("ንመጻሕፍቲ")

    # Reordered (transposed) & missing-character suggestions
    assert pipeline.speller.suggest("መጻፍሕቲ")[0] == "መጻሕፍቲ"
    assert pipeline.speller.suggest("ምሕምዳር")[0] == "ምምሕዳር"
    assert pipeline.speller.suggest("መጽፍ")[0] == "መጽሓፍ"
    assert "ትግርኛ" in pipeline.speller.suggest("ትግኛ")[:3]
    # Clitic-wrapped transposition: ንዝግርሐን -> ንዝርግሐን must rank #1, and unrelated ignore_words must not pollute
    sugs_zrg = pipeline.speller.suggest(
        "ንዝግርሐን",
        ignore_words={"ንወንጌላት", "ንግስነቱን", "ንባዕሎምውን", "ንንጽጽር", "ንግስናን"},
    )
    assert sugs_zrg[0] == "ንዝርግሐን"
    assert "ንወንጌላት" not in sugs_zrg

    matches = pipeline.check("ገብረረ።")
    sp_matches = [m for m in matches if m.rule_id == "MORFOLOGIK_RULE_TI"]
    assert len(sp_matches) == 1
    assert "ገበረ" in sp_matches[0].replacements
    assert sp_matches[0].offset == 0
    assert sp_matches[0].length == len("ገብረረ")

    # ሳላ paradigm (all genders/numbers + enclitics), ተገለሀ, ተሓሳሰብ, and standalone ውን exclusion
    for ok_tok in ("ሳልኡንውን", "ሳልአንውን", "ሳልአን", "ሳላኻ", "ሳላኽን", "ብሳልአንውን", "ተገለሀ", "ተሓሳሰብ", "እውን"):
        assert pipeline.speller.is_correct(ok_tok), f"Expected {ok_tok!r} to be valid"
        assert pipeline.check(f"{ok_tok}።") == [], f"Expected {ok_tok!r} to produce no errors"
    assert not pipeline.speller.is_correct("ውን")
    # Invariant: every returned suggestion must be accepted on re-check
    for typo in ("ገብረረ", "ሳልአንውንንን", "ክሓቱእውን", "ገብረረ'ውን"):
        for sug in pipeline.speller.suggest(typo):
            assert pipeline.speller.is_correct(sug), f"Suggested word {sug!r} failed is_correct()"


def test_archaic_geez_normalization(pipeline: TigrinyaPipeline):
    text = "ሠርሐ።"
    matches = pipeline.check(text)
    archaic = [m for m in matches if m.rule_id == "TI_ARCHAIC_GEEZ"]
    assert len(archaic) == 1
    assert "ሰርሐ" in archaic[0].replacements
    assert text[archaic[0].offset : archaic[0].offset + archaic[0].length] == "ሠርሐ"
    # Should not duplicate with MORFOLOGIK_RULE_TI when normalized word is valid
    assert "MORFOLOGIK_RULE_TI" not in _ids(matches)


def test_punctuation_whitespace_and_brackets(pipeline: TigrinyaPipeline):
    text = "ሰላም  ።ኣስመራ, (ሓደ"
    matches = pipeline.check(text)
    ids = _ids(matches)
    assert "WHITESPACE_RULE" in ids
    assert "TI_PUNCTUATION_RULE" in ids
    assert "TI_UNPAIRED_BRACKETS" in ids

    sub_ids = {m.sub_id for m in matches if m.sub_id}
    assert "SPACE_BEFORE_PUNCT" in sub_ids
    assert "MISSING_SPACE_AFTER_PUNCT" in sub_ids
    assert "ASCII_PUNCT_IN_GEEZ" in sub_ids


def test_spelling_coherency(pipeline: TigrinyaPipeline):
    text = "ኩሉ ሰብ ምስ ኵሉ ክሰርሕ ኣለዎ።"
    matches = pipeline.check(text)
    coh = [m for m in matches if m.rule_id == "TI_SPELLING_COHERENCY"]
    assert len(coh) == 1
    assert text[coh[0].offset : coh[0].offset + coh[0].length] == "ኵሉ"
    assert coh[0].replacements == ["ኩሉ"]


def test_word_repeat_and_reduplicative_exception(pipeline: TigrinyaPipeline):
    bad = pipeline.check("ኣብ ኣብ ኣስመራ።")
    assert "TI_WORD_REPEAT_RULE" in _ids(bad)

    ok = pipeline.check("ቀስ ቀስ ኢሉ ከደ።")
    assert "TI_WORD_REPEAT_RULE" not in _ids(ok)


def test_word_boundary_split(pipeline: TigrinyaPipeline):
    # Protected words must NOT be flagged
    ok = pipeline.check("ስለምንታይ ስለዚ ካብኣቶም ናብራኦምን ከደ።")
    assert "TI_WORD_BOUNDARY_SPLIT" not in _ids(ok)

    # Wrongly merged ስለ+verb and ካብ+noun should be flagged ONCE each (no duplicate speller card)
    bad_text = "ስለገበረ ካብፖለቲካ ከደ።"
    bad = pipeline.check(bad_text)
    assert _ids(bad) == ["TI_WORD_BOUNDARY_SPLIT", "TI_WORD_BOUNDARY_SPLIT"]
    assert bad[0].replacements == ["ስለ ገበረ"]
    assert bad[1].replacements == ["ካብ ፖለቲካ"]
    assert "<suggestion>" not in bad[0].message

    # Regression for ስለዝስመዓኒ (single TI_WORD_BOUNDARY_SPLIT card, no duplicate MORFOLOGIK_RULE_TI)
    slez = pipeline.check("ስለዝስመዓኒ።")
    assert _ids(slez) == ["TI_WORD_BOUNDARY_SPLIT"]
    assert slez[0].replacements == ["ስለ ዝስመዓኒ"]


def test_wrong_word_in_context(pipeline: TigrinyaPipeline):
    text = "ሀደ መዓልቲ መጸ።"
    matches = pipeline.check(text)
    ctx_matches = [m for m in matches if m.rule_id == "TI_WRONG_WORD_IN_CONTEXT"]
    assert len(ctx_matches) == 1
    assert ctx_matches[0].replacements == ["ሓደ"]


def test_yaml_grammar_rules(pipeline: TigrinyaPipeline):
    m1 = pipeline.check("ቤት ክርስትያን ኣስመራ።")
    assert "TI_BETE_KRSTIAN" in _ids(m1)

    m2 = pipeline.check("ንሶም ተመሃሮ እዩ።")
    cop = [m for m in m2 if m.rule_id == "TI_COPULA_PLURAL_MISMATCH_EYU"]
    assert len(cop) == 1
    assert cop[0].replacements == ["እዮም"]

    m3 = pipeline.check("ንሳ መምህር እዩ።")
    assert "TI_COPULA_FEMININE_MISMATCH" in _ids(m3)

    m4 = pipeline.check("ክእለት ናይ ጸሓፋይ ጽቡቕ እዩ።")
    assert "TI_NO_NAY_BETWEEN_NOUN" in _ids(m4)

    m5 = pipeline.check("ንሱ ኣይ ገበረን።")
    neg = [m for m in m5 if m.rule_id == "TI_SEPARATE_NEGATION_AY"]
    assert len(neg) == 1
    assert neg[0].replacements == ["ኣይገበረን"]


def test_rule_filtering_and_ignore_words(pipeline: TigrinyaPipeline):
    text = "ገብረረ ።"
    disabled = pipeline.check(text, disabled_rules=["MORFOLOGIK_RULE_TI"])
    assert "MORFOLOGIK_RULE_TI" not in _ids(disabled)
    assert "TI_PUNCTUATION_RULE" in _ids(disabled)

    only_sp = pipeline.check(text, enabled_rules=["MORFOLOGIK_RULE_TI"], enabled_only=True)
    assert _ids(only_sp) == ["MORFOLOGIK_RULE_TI"]

    ignored = pipeline.check("ገብረረ።", ignore_words={"ገብረረ"})
    assert "MORFOLOGIK_RULE_TI" not in _ids(ignored)


def test_apostrophe_clitics_and_contractions(pipeline: TigrinyaPipeline):
    # Allowed enclitics: both word+suffix and word'suffix must pass cleanly
    for ok_sent in (
        "ክሓቱውን ይኽእሉ እዮም።",
        "ክሓቱ'ውን ይኽእሉ እዮም።",
        "ከምኡዶ ኣይኮነን፧",
        "ከምኡ'ዶ ኣይኮነን፧",
        "ንሱ'ኳ መጺኡ እዩ።",
        "ንሱኳ መጺኡ እዩ።",
        "ግበር'ሞ ክንርኢ።",
        "ሓቂ'ኮ እዩ።",
        "ንሱ 'ሰላም' ኢሉ።",
    ):
        assert pipeline.check(ok_sent) == [], f"Unexpected matches for {ok_sent!r}: {pipeline.check(ok_sent)}"

    # Un-elided attached እውን -> flagged by speller suggesting ውን (not 'ውን) and spaced እውን
    m_unelided = pipeline.check("ክሓቱእውን።")
    sp_unelided = [m for m in m_unelided if m.rule_id == "MORFOLOGIK_RULE_TI"]
    assert len(sp_unelided) == 1
    assert sp_unelided[0].replacements[0] == "ክሓቱውን"
    assert "ክሓቱ እውን" in sp_unelided[0].replacements

    # Disabling TI_APOSTROPHE_CONTRACTION cleanly skips apostrophe rules without flagging as typos
    assert pipeline.check("ይኽእሉ'ዮም።", disabled_rules=["TI_APOSTROPHE_CONTRACTION"]) == []

    # Misspelled base + 'ውን -> suggest correction with ውን (not 'ውን)
    m_typo = pipeline.check("ገብረረ'ውን።")
    sp_typo = [m for m in m_typo if m.rule_id == "MORFOLOGIK_RULE_TI"]
    assert len(sp_typo) == 1
    assert any(s.endswith("ውን") and "'" not in s for s in sp_typo[0].replacements)

    # Split-required contractions: copula ('ዮም), existential ('ሎ), demonstrative ('ዚ), 'ምበር
    m_cop = pipeline.check("ይኽእሉ'ዮም።")
    assert [m.rule_id for m in m_cop] == ["TI_APOSTROPHE_CONTRACTION"]
    assert m_cop[0].replacements == ["ይኽእሉ እዮም"]

    m_cop_sp = pipeline.check("ይኽእሉ 'ዮም።")
    assert [m.rule_id for m in m_cop_sp] == ["TI_APOSTROPHE_CONTRACTION"]
    assert m_cop_sp[0].replacements == ["እዮም"]

    m_ex = pipeline.check("ከምኡ'ሎ።")
    assert m_ex[0].replacements == ["ከምኡ ኣሎ"]

    m_dem = pipeline.check("ኣብ'ዚ።")
    assert m_dem[0].replacements == ["ኣብ እዚ", "ኣብዚ"]

    m_conj = pipeline.check("ከምኡ'ምበር።")
    assert m_conj[0].replacements == ["ከምኡ እምበር"]


def test_tiroberta_reranker_and_fallback():
    captured = {}

    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        calls["count"] += 1
        body = json.loads(request.content.decode("utf-8"))
        captured["items"] = body["items"]
        # Flip order so "ፈረስ" ranks ahead of "ፋራስ" based on sentence context
        return httpx.Response(
            200,
            json={
                "model": "fgaim/tiroberta-base",
                "device": "cpu",
                "results": [
                    {
                        "suggestions": [
                            {"word": "ፈረስ", "mlm_score": -1.1, "edit_cost": 0.2, "combined_score": -1.4},
                            {"word": "ፋራስ", "mlm_score": -3.5, "edit_cost": 0.2, "combined_score": -3.8},
                        ]
                    }
                ],
            },
        )

    speller = TigrinyaDFASpeller.from_words(["ሓደ", "ሰብኣይ", "ፋራስ", "ፈረስ", "ይጋልብ", "ኣሎ"], freqs={"ፋራስ": 9999, "ፈረስ": 10})
    tagger = TigrinyaTagger.from_dict({})
    reranker = TiRoBERTaReranker(
        "http://tiroberta-api:8000",
        client=httpx.Client(base_url="http://tiroberta-api:8000", transport=httpx.MockTransport(handler)),
    )
    pipe = TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger, reranker=reranker)

    # Default use_context=False acts as if TiRoBERTa does not exist (0 HTTP calls, keeps DFA/freq order)
    default_m = pipe.check("ሓደ ሰብኣይ ፋርስ ይጋልብ ኣሎ።")
    assert [m for m in default_m if m.rule_id == "MORFOLOGIK_RULE_TI"][0].replacements[0] == "ፋራስ"
    assert not pipe.last_context_rerank_used
    assert calls["count"] == 0

    # Explicit use_context=True calls reranker and ranks "ፈረስ" #1 in context
    matches = pipe.check("ሓደ ሰብኣይ ፋርስ ይጋልብ ኣሎ።", use_context=True)
    sp_m = [m for m in matches if m.rule_id == "MORFOLOGIK_RULE_TI"]
    assert len(sp_m) == 1
    assert sp_m[0].replacements[0] == "ፈረስ"
    assert calls["count"] > 0
    assert "ሓደ ሰብኣይ" in captured["items"][0]["left_context"]
    assert "ይጋልብ ኣሎ።" in captured["items"][0]["right_context"]

    # Per-request toggle: use_context=False bypasses reranker and keeps DFA/freq order
    prev_calls = calls["count"]
    no_ctx_m = pipe.check("ሓደ ሰብኣይ ፋርስ ይጋልብ ኣሎ።", use_context=False)
    assert [m for m in no_ctx_m if m.rule_id == "MORFOLOGIK_RULE_TI"][0].replacements[0] == "ፋራስ"
    assert not pipe.last_context_rerank_used
    assert calls["count"] == prev_calls

    # Graceful fallback when tiroberta-api returns 503
    down_reranker = TiRoBERTaReranker(
        "http://tiroberta-api:8000",
        client=httpx.Client(
            base_url="http://tiroberta-api:8000",
            transport=httpx.MockTransport(lambda _: httpx.Response(503)),
        ),
    )
    pipe_down = TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger, reranker=down_reranker)
    fallback_m = pipe_down.check("ሓደ ሰብኣይ ፋርስ ይጋልብ ኣሎ።", use_context=True)
    assert [m for m in fallback_m if m.rule_id == "MORFOLOGIK_RULE_TI"][0].replacements[0] == "ፋራስ"


def test_tiroberta_mask_candidates_and_real_word_confusion():
    import json

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        results = []
        for item in body["items"]:
            # Case A: misspelled ሕርትር -> DFA doesn't have ኤርትራ, but mask_predictions suggests it!
            if any(c["word"] == "ሕርር" for c in item["candidates"]):
                results.append(
                    {
                        "suggestions": [
                            {"word": "ሕርር", "mlm_score": -9.5, "edit_cost": 0.85, "combined_score": -10.775},
                        ],
                        "mask_predictions": [
                            {"word": "ኤርትራ", "mlm_score": -0.4},
                            {"word": "ኢትዮጵያ", "mlm_score": -1.8},  # far edit distance -> filtered out!
                        ],
                    }
                )
            # Case B: misplaced valid word ፋራስ -> ፈረስ wins decisively in context
            elif any(c["word"] == "ፋራስ" for c in item["candidates"]):
                results.append(
                    {
                        "suggestions": [
                            {"word": "ፈረስ", "mlm_score": -0.8, "edit_cost": 0.4, "combined_score": -1.4},
                            {"word": "ፋራስ", "mlm_score": -8.2, "edit_cost": 0.0, "combined_score": -8.2},
                        ],
                        "mask_predictions": [],
                    }
                )
            else:
                results.append({"suggestions": [], "mask_predictions": []})
        return httpx.Response(200, json={"model": "fgaim/tiroberta-base", "device": "cpu", "results": results})

    speller = TigrinyaDFASpeller.from_words(
        ["ከተማ", "ኣስመራ", "ኣብ", "ሃገረ", "ኤርትራ", "ኢትዮጵያ", "ትርከብ", "ሕርር", "ሓደ", "ሰብኣይ", "ፋራስ", "ፈረስ", "ይጋልብ", "ኣሎ"],
        freqs={"ሕርር": 100, "ኤርትራ": 5000, "ፋራስ": 200, "ፈረስ": 500},
    )
    tagger = TigrinyaTagger.from_dict({})
    reranker = TiRoBERTaReranker(
        "http://tiroberta-api:8000",
        client=httpx.Client(base_url="http://tiroberta-api:8000", transport=httpx.MockTransport(handler)),
    )
    pipe = TigrinyaPipeline(settings.data_dir, speller=speller, tagger=tagger, reranker=reranker)

    # 1. Misspelled ሕርትር gets ኤርትራ from LLM mask_predictions (#1) when use_context=True
    m_spell = pipe.check("ከተማ ኣስመራ ኣብ ሃገረ ሕርትር ትርከብ።", use_context=True)
    sp_hits = [m for m in m_spell if m.rule_id == "MORFOLOGIK_RULE_TI"]
    assert len(sp_hits) == 1
    assert sp_hits[0].replacements[0] == "ኤርትራ"
    assert "ኢትዮጵያ" not in sp_hits[0].replacements

    # 2. Misplaced valid word ፋራስ flagged by TI_CONTEXT_CONFUSION when use_context=True, silent by default / False
    m_ctx = pipe.check("ሓደ ሰብኣይ ፋራስ ይጋልብ ኣሎ።", use_context=True)
    ctx_hits = [m for m in m_ctx if m.rule_id == "TI_CONTEXT_CONFUSION"]
    assert len(ctx_hits) == 1
    assert ctx_hits[0].replacements[0] == "ፈረስ"

    m_default = pipe.check("ሓደ ሰብኣይ ፋራስ ይጋልብ ኣሎ።")
    assert "TI_CONTEXT_CONFUSION" not in [m.rule_id for m in m_default]

    m_no_ctx = pipe.check("ሓደ ሰብኣይ ፋራስ ይጋልብ ኣሎ።", use_context=False)
    assert "TI_CONTEXT_CONFUSION" not in [m.rule_id for m in m_no_ctx]

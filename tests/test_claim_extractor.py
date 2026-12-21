from __future__ import annotations

from llm.brain_base import Brain
from llm.types import LLMResult, ModelConfig
from memory.claim_extractor import ClaimExtractor, ExtractorConfig
from shared.canonical_atom_models import ClaimExtractionInput, ClaimType, utc_now_iso
from shared.models import LLMMessage


class JsonBrain(Brain):
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def generate(self, messages: list[LLMMessage], config: ModelConfig | None = None) -> LLMResult:
        del messages, config
        self.calls += 1
        return LLMResult(text=self.text)


def _payload(text: str) -> ClaimExtractionInput:
    return ClaimExtractionInput(
        text=text,
        source_kind="chat.user_input",
        source_id="session-1",
        lang_hint="ru",
        created_at=utc_now_iso(),
    )


def test_claim_extractor_explicit_ru_preference() -> None:
    extractor = ClaimExtractor()
    claims = extractor.extract(_payload("запомни: я предпочитаю короткие ответы"))

    assert len(claims) == 1
    claim = claims[0]
    assert claim.claim_type is ClaimType.PREFERENCE
    assert claim.is_explicit is True
    assert claim.stable_key == "preference:response_length"


def test_claim_extractor_en_policy() -> None:
    extractor = ClaimExtractor()
    claims = extractor.extract(_payload("Rule: do not use emoji in answers"))

    assert len(claims) == 1
    claim = claims[0]
    assert claim.claim_type is ClaimType.POLICY
    assert claim.stable_key == "policy:avoid_emoji"


def test_policy_trigger_must_end_at_word_boundary() -> None:
    extractor = ClaimExtractor()
    for text in (
        "do nothing about emoji",
        "alwaysomething include sources",
        "donts use emoji",
        "избегайка emoji",
        "не делайка emoji",
        "всегда делайка emoji",
    ):
        assert extractor.extract(_payload(text)) == [], text
    for text, key in (
        ("do not use emoji", "policy:avoid_emoji"),
        ("always include sources", "policy:include_sources"),
        ("не делай emoji", "policy:avoid_emoji"),
        ("избегай emoji", "policy:avoid_emoji"),
        ("правило: не делай emoji", "policy:avoid_emoji"),
    ):
        claims = extractor.extract(_payload(text))
        assert [claim.stable_key for claim in claims] == [key], text


def test_claim_extractor_ignores_noise() -> None:
    extractor = ClaimExtractor()
    claims = extractor.extract(_payload("hello there, just chatting"))
    assert claims == []


def test_claim_extractor_stable_key_is_deterministic() -> None:
    extractor = ClaimExtractor()
    first = extractor.extract(_payload("remember i prefer markdown output"))
    second = extractor.extract(_payload("remember i prefer markdown output"))

    assert first and second
    assert first[0].stable_key == second[0].stable_key
    assert first[0].stable_key == "preference:response_format"


def test_claim_extractor_llm_enriches_explicit_remember_only() -> None:
    brain = JsonBrain(
        """
        [
          {
            "claim_type": "ENVIRONMENT",
            "stable_key": "environment:editor",
            "value_json": {"value": "neovim"},
            "summary_text": "user editor is neovim",
            "confidence": 0.88
          }
        ]
        """
    )
    extractor = ClaimExtractor(
        ExtractorConfig(enable_llm_enrichment=True),
        brain=brain,
    )

    claims = extractor.extract(_payload("remember i prefer markdown output and use neovim"))

    stable_keys = {claim.stable_key for claim in claims}
    assert "preference:response_format" in stable_keys
    assert "environment:editor" in stable_keys
    assert brain.calls == 1


def test_claim_extractor_does_not_llm_enrich_non_explicit_text() -> None:
    brain = JsonBrain(
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"value_json":{"value":"neovim"},"summary_text":"editor","confidence":0.8}]'
    )
    extractor = ClaimExtractor(
        ExtractorConfig(enable_llm_enrichment=True),
        brain=brain,
    )

    claims = extractor.extract(_payload("i use neovim"))

    assert claims == []
    assert brain.calls == 0


def test_claim_extractor_invalid_llm_json_keeps_deterministic_fallback() -> None:
    brain = JsonBrain("not json")
    extractor = ClaimExtractor(
        ExtractorConfig(enable_llm_enrichment=True),
        brain=brain,
    )

    claims = extractor.extract(_payload("remember my laptop hostname is alpha"))

    assert [claim.stable_key for claim in claims] == ["fact:my_laptop_hostname_is_alpha"]
    assert brain.calls == 1


def _llm_extractor(text: str) -> ClaimExtractor:
    return ClaimExtractor(
        ExtractorConfig(enable_llm_enrichment=True),
        brain=JsonBrain(text),
    )


def test_llm_nan_confidence_does_not_crash_extraction() -> None:
    extractor = _llm_extractor(
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"value_json":{"value":"neovim"},"summary_text":"editor","confidence":NaN}]'
    )
    claims = extractor.extract(_payload("remember i use neovim"))
    editor = [c for c in claims if c.stable_key == "environment:editor"]
    assert len(editor) == 1
    assert editor[0].confidence == 0.75


def test_llm_stable_key_is_slug_normalized() -> None:
    extractor = _llm_extractor(
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:My Editor!!",'
        '"value_json":{"value":"neovim"},"summary_text":"editor","confidence":0.8}]'
    )
    claims = extractor.extract(_payload("remember i use neovim"))
    assert "environment:my_editor" in {claim.stable_key for claim in claims}


def test_llm_oversized_summary_and_value_are_rejected() -> None:
    long_summary = "x" * 501
    extractor = _llm_extractor(
        '[{"claim_type":"FACT","stable_key":"fact:a","value_json":{"text":"a"},'
        f'"summary_text":"{long_summary}","confidence":0.8}},'
        '{"claim_type":"FACT","stable_key":"fact:b",'
        f'"value_json":{{"text":"{"y" * 4001}"}},"summary_text":"b","confidence":0.8}}]'
    )
    claims = extractor.extract(_payload("remember something"))
    # Only the deterministic fallback survives; both LLM items are rejected.
    assert [claim.stable_key for claim in claims] == ["fact:something"]


def test_llm_duplicate_stable_key_first_wins() -> None:
    extractor = _llm_extractor(
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"value_json":{"value":"neovim"},"summary_text":"editor","confidence":0.8},'
        '{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"value_json":{"value":"emacs"},"summary_text":"editor","confidence":0.9}]'
    )
    claims = extractor.extract(_payload("remember i use neovim"))
    editor = [c for c in claims if c.stable_key == "environment:editor"]
    assert len(editor) == 1
    assert editor[0].value_json == {"value": "neovim"}


def test_llm_duplicate_json_keys_rejected() -> None:
    # Duplicate keys in untrusted LLM JSON must not last-wins replace
    # stable_key/confidence; the whole LLM payload is dropped and only
    # the deterministic fallback survives.
    extractor = _llm_extractor(
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"stable_key":"environment:other",'
        '"value_json":{"value":"neovim"},"summary_text":"editor",'
        '"confidence":0.1,"confidence":0.99}]'
    )
    claims = extractor.extract(_payload("remember i use neovim"))
    assert [claim.stable_key for claim in claims] == ["fact:i_use_neovim"]


def test_llm_deep_and_surrogate_json_rejected() -> None:
    # Slice 119: unbounded nesting must not escape as RecursionError
    # past the ValueError catch, and a lone surrogate must not reach
    # persisted claim text; only the deterministic fallback survives.
    deep = "[" * 5000 + "]" * 5000
    for raw in (
        deep,
        '[{"claim_type":"ENVIRONMENT","stable_key":"environment:editor",'
        '"value_json":{"value":"neovim"},"summary_text":"ed\\ud800itor",'
        '"confidence":0.8}]',
    ):
        claims = _llm_extractor(raw).extract(_payload("remember i use neovim"))
        assert [claim.stable_key for claim in claims] == ["fact:i_use_neovim"]


def test_extractor_config_rejects_negative_llm_cap() -> None:
    import pytest

    with pytest.raises(ValueError, match="llm_max_claims_per_call"):
        ExtractorConfig(llm_max_claims_per_call=-1)


def _only_key(text: str) -> str:
    claims = ClaimExtractor().extract(_payload(text))
    assert len(claims) == 1
    return claims[0].stable_key


def test_russian_facts_do_not_collapse_to_general() -> None:
    cat = _only_key("запомни: мой кот рыжий")
    dog = _only_key("запомни: моя собака чёрная")
    assert cat != dog
    assert not cat.endswith(":general")
    assert not dog.endswith(":general")
    # Тот же текст — та же идентичность (support, а не новый атом).
    assert _only_key("запомни: мой кот рыжий") == cat


def test_russian_preferences_do_not_collapse() -> None:
    tea = _only_key("запомни: я предпочитаю чай")
    coffee = _only_key("запомни: я предпочитаю кофе")
    assert tea != coffee
    assert tea.startswith("preference:raw_h")
    # Известные hint-ключи не меняются.
    assert _only_key("запомни: я предпочитаю короткие ответы") == ("preference:response_length")


def test_mixed_language_facts_keep_identity() -> None:
    cat = _only_key("запомни: мой кот is рыжий")
    dog = _only_key("запомни: моя собака is чёрная")
    assert cat != dog
    assert "_h_" in cat


def test_long_facts_with_same_prefix_do_not_collapse() -> None:
    prefix = "запомни: " + "очень длинный факт про кота " * 4
    assert _only_key(prefix + "рыжий") != _only_key(prefix + "чёрный")


def test_ascii_stable_keys_unchanged() -> None:
    assert _only_key("remember: my laptop hostname is alpha") == (
        "fact:my_laptop_hostname_is_alpha"
    )


def test_ascii_truncation_does_not_collapse_tails() -> None:
    # Slice 43: обрезанный ASCII slug несёт hash идентичности, разные
    # хвосты за границей truncation не схлопываются в один атом.
    key_b = _only_key("remember i prefer " + "a" * 79 + " b")
    key_c = _only_key("remember i prefer " + "a" * 79 + " c")
    assert key_b != key_c
    assert "_h_" in key_b
    long_a = _only_key("remember: " + "alpha " * 20 + "red")
    long_b = _only_key("remember: " + "alpha " * 20 + "blue")
    assert long_a != long_b


def test_emoji_identity_does_not_collapse() -> None:
    assert _only_key("запомни: ☕") != _only_key("запомни: 🍺")


def test_nfc_equivalent_text_same_key() -> None:
    precomposed = "запомни: йога по утрам"
    decomposed = "запомни: и\u0306ога по утрам"
    assert _only_key(precomposed) == _only_key(decomposed)


def test_policy_canonical_key_requires_matching_polarity() -> None:
    # Opposite policies must not mint the canonical key of their
    # negation: identity would collide with the real atom.
    assert _only_key("запомни: всегда делай emoji в каждом ответе") != ("policy:avoid_emoji")
    assert _only_key("remember: do not include sources") != "policy:include_sources"
    assert _only_key("запомни: всегда делай unsafe операции") != ("policy:safety_guardrails")
    # Matching polarity keeps the canonical keys.
    assert _only_key("запомни: не делай emoji в ответах") == "policy:avoid_emoji"
    assert _only_key("remember: always include sources") == "policy:include_sources"
    assert _only_key("запомни: правило: указывай источники") == ("policy:include_sources")
    assert _only_key("remember: rule: no emoji") == "policy:avoid_emoji"
    assert _only_key("remember: do not run unsafe operations") == ("policy:safety_guardrails")
    assert _only_key("запомни: правило: безопасность прежде всего") == ("policy:safety_guardrails")


def test_preference_hint_requires_word_context() -> None:
    assert _only_key("запомни: я предпочитаю shortbread") != ("preference:response_length")
    assert _only_key("remember i prefer short answers") == ("preference:response_length")
    assert _only_key("запомни: я предпочитаю русский чай") != ("preference:response_language")
    assert _only_key("запомни: я предпочитаю русский язык") == ("preference:response_language")
    assert _only_key("remember i prefer english answers") == ("preference:response_language")


def test_policy_inner_negation_blocks_canonical() -> None:
    # Review FAIL cases: inner negation/avoid flips effective polarity.
    assert _only_key("запомни: всегда делай ответы без источников") != ("policy:include_sources")
    assert _only_key("remember: always include no sources") != ("policy:include_sources")
    assert _only_key("запомни: правило: указывай без источников") != ("policy:include_sources")
    assert _only_key("remember: do not avoid emoji") != "policy:avoid_emoji"
    assert _only_key("запомни: не избегай emoji") != "policy:avoid_emoji"
    assert _only_key("remember: do not avoid unsafe operations") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: safety is not important") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: donut emoji") != "policy:avoid_emoji"
    # Matching effective polarity keeps canonical keys.
    assert _only_key("remember: always avoid emoji") == "policy:avoid_emoji"
    assert _only_key("remember: do not use emojis") == "policy:avoid_emoji"
    assert _only_key("запомни: правило: указывайте источники") == ("policy:include_sources")
    assert _only_key("remember: rule: cite sources") == "policy:include_sources"
    assert _only_key("remember: rule: be safe") == "policy:safety_guardrails"
    assert _only_key("remember: always act safely") == "policy:safety_guardrails"
    # Safe-topic mismatch is polarity-qualified, opposite rules differ.
    assert _only_key("remember: do not be safe") != "policy:safety_guardrails"
    assert _only_key("remember: do not be safe") != _only_key("remember: rule: be safe")


def test_preference_context_variants() -> None:
    assert _only_key("remember i prefer shorter answers") == ("preference:response_length")
    assert _only_key("запомни: я предпочитаю ответы короче") == ("preference:response_length")
    assert _only_key("запомни: я предпочитаю по-русски") == ("preference:response_language")
    assert _only_key("remember i prefer in english please") == ("preference:response_language")
    assert _only_key("remember i prefer english breakfast tea, answer quickly") != (
        "preference:response_language"
    )


def test_policy_negated_avoid_and_contractions() -> None:
    assert _only_key("remember: rule: do not avoid emoji") != "policy:avoid_emoji"
    assert _only_key("запомни: правило: не избегай emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: never avoid emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: don't include sources") != ("policy:include_sources")
    assert _only_key("remember: rule: sources aren't required") != ("policy:include_sources")
    assert _only_key("remember: rule: safety isn't important") != ("policy:safety_guardrails")
    assert _only_key("запомни: правило: безопасность неважна") != ("policy:safety_guardrails")
    assert _only_key("запомни: не всегда делай emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: avoiding emoji") == "policy:avoid_emoji"
    assert _only_key("запомни: правило: укажи источники") == ("policy:include_sources")


def test_policy_contractions_need_word_boundary() -> None:
    # DOT P2: contraction stems inside ordinary words ("arent" in
    # "transparent"/"parent", "cant" in "scant") are not negation and
    # must not flip polarity or block the canonical key.
    assert not _only_key("remember: always be transparent about sources").startswith(
        "policy:negative"
    )
    assert _only_key("remember: do not use parent emoji").startswith("policy:negative")
    assert not _only_key("remember: rule: scant emoji").startswith("policy:negative")
    # Real contractions, with and without the apostrophe, still negate:
    # the qualified key must carry negative polarity, not merely differ
    # from the canonical key.
    for rule in (
        "don't include sources",
        "dont include sources",
        "sources aren't required",
        "sources arent required",
        "safety can't matter",
        "safety cant matter",
        "safety ain't important",
        "safety aint important",
    ):
        assert _only_key(f"remember: rule: {rule}").startswith("policy:negative"), rule
    # "aint" inside ordinary words is not negation either.
    assert not _only_key("remember: rule: safety saint important").startswith("policy:negative")
    # Russian markers and avoid verbs keep negating on a word boundary.
    assert _only_key("запомни: правило: никогда не указывай источники").startswith(
        "policy:negative"
    )
    assert _only_key("запомни: правило: избегай emoji") == "policy:avoid_emoji"
    # "leave out" is an avoid marker only as whole words, not in "output".
    assert not _only_key("remember: rule: leave output as is").startswith("policy:negative")
    assert _only_key("remember: rule: leave out emoji").startswith("policy:negative")
    # "does not" negates only as whole words, not inside "does nothing".
    assert not _only_key("remember: rule: safety does nothing").startswith("policy:negative")
    assert _only_key("remember: rule: safety does not matter").startswith("policy:negative")


def test_policy_conservative_minting() -> None:
    assert _only_key("запомни: не всегда делай ответы с источниками") != ("policy:include_sources")
    assert _only_key("remember: not always include sources") != ("policy:include_sources")
    assert _only_key("remember: not always avoid emoji") != "policy:avoid_emoji"
    assert _only_key("remember: always use emoji without exception") != ("policy:avoid_emoji")
    assert _only_key("remember: do not forbid emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: emoji are not forbidden") != ("policy:avoid_emoji")
    assert _only_key("remember: always omit sources") != "policy:include_sources"
    assert _only_key("remember: rule: ignore safety") != "policy:safety_guardrails"
    assert _only_key("remember: rule: safety is optional") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: dont include sources") != ("policy:include_sources")
    assert _only_key("remember: rule: safety isnt important") != ("policy:safety_guardrails")
    assert _only_key("remember i prefer short") == "preference:response_length"
    assert _only_key("remember i prefer english please") == ("preference:response_language")


def test_policy_construction_bound_minting() -> None:
    assert _only_key("remember: do not always use emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: not always use emoji") != "policy:avoid_emoji"
    assert _only_key("remember: always use emoji, no exceptions") != ("policy:avoid_emoji")
    assert _only_key("remember: always exclude sources") != "policy:include_sources"
    assert _only_key("remember: always disregard safety") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: safety is unnecessary") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: safety mustn't matter") != ("policy:safety_guardrails")
    assert _only_key("remember: do not avoid sources") != "policy:include_sources"
    assert _only_key("remember: always use emoji without sources") != ("policy:avoid_emoji")
    assert _only_key("remember: always avoid unsafe operations and use emoji") != (
        "policy:avoid_emoji"
    )
    # Explicit constructions still mint.
    assert _only_key("remember: rule: be safe") == "policy:safety_guardrails"
    assert _only_key("remember: always include sources") == "policy:include_sources"


def test_policy_other_object_negation_no_mint() -> None:
    assert _only_key("remember: always use emoji, not plain text") != ("policy:avoid_emoji")
    assert _only_key("remember: always use emoji without fail") != ("policy:avoid_emoji")
    assert _only_key("remember: always avoid plain text and use emoji") != ("policy:avoid_emoji")
    assert _only_key("remember: do not forget emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: emoji are not required") != ("policy:avoid_emoji")
    assert _only_key("remember: always delete sources") != "policy:include_sources"
    assert _only_key("remember: always neglect safety") != ("policy:safety_guardrails")
    assert _only_key("remember: rule: safety first is nonsense") != ("policy:safety_guardrails")
    # Contrast tail does not break genuine constructions.
    assert _only_key("remember: always include sources, not opinions") == ("policy:include_sources")
    assert _only_key("remember: always be safe, not sorry") == ("policy:safety_guardrails")


def test_policy_exception_scope_no_mint() -> None:
    assert _only_key("remember: always avoid everything but emoji") != ("policy:avoid_emoji")
    assert _only_key("remember: always include everything but sources") != (
        "policy:include_sources"
    )
    assert _only_key("remember: always avoid everything but unsafe operations") != (
        "policy:safety_guardrails"
    )
    assert _only_key("remember: always use not only emoji but also text") != ("policy:avoid_emoji")
    assert _only_key("remember: rule: never too many emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: you may include sources") != ("policy:include_sources")
    assert _only_key("remember: always avoid all emoji") == "policy:avoid_emoji"
    assert _only_key("remember: always include all sources") == ("policy:include_sources")


def test_policy_matrix_scope_no_mint() -> None:
    assert _only_key("remember: rule: it is forbidden to avoid emoji") != ("policy:avoid_emoji")
    assert _only_key("remember: rule: it is wrong to include sources") != ("policy:include_sources")
    assert _only_key("remember: rule: nobody should include sources") != ("policy:include_sources")
    assert _only_key("remember: always avoid emoji-free answers") != ("policy:avoid_emoji")
    assert _only_key("remember: always include source-free answers") != ("policy:include_sources")
    assert _only_key("remember: rule: you can include sources") != ("policy:include_sources")
    assert _only_key("remember: rule: optionally include sources") != ("policy:include_sources")
    assert _only_key("remember: always avoid emoji") == "policy:avoid_emoji"
    assert _only_key("remember: always include sources") == "policy:include_sources"


def test_policy_prefix_matrix_no_mint() -> None:
    assert _only_key("remember: it is forbidden to always include sources") != (
        "policy:include_sources"
    )
    assert _only_key("remember: you can always include sources") != ("policy:include_sources")
    assert _only_key("remember: nobody should always include sources") != ("policy:include_sources")
    assert _only_key("remember: always include sources-free answers") != ("policy:include_sources")
    assert _only_key("remember: always include sources if you like") != ("policy:include_sources")
    assert _only_key("remember: please always include sources") == ("policy:include_sources")


def test_policy_evaluative_tail_no_mint() -> None:
    assert _only_key("remember: rule: avoiding emoji is a mistake") != ("policy:avoid_emoji")
    assert _only_key("remember: rule: include sources is a bad idea") != ("policy:include_sources")
    assert _only_key("remember: always include sources whenever you want") != (
        "policy:include_sources"
    )
    assert _only_key("remember: always avoid emoji\u2011free answers") != ("policy:avoid_emoji")


def test_policy_tail_whitelist() -> None:
    assert _only_key("remember: rule: avoiding emoji is stupid") != ("policy:avoid_emoji")
    assert _only_key("remember: rule: include sources is pointless") != ("policy:include_sources")
    assert _only_key("remember: always include sources if you prefer") != ("policy:include_sources")
    assert _only_key("remember: always avoid emoji/free answers") != ("policy:avoid_emoji")
    assert _only_key("remember: always avoid emoji in answers") == ("policy:avoid_emoji")
    assert _only_key("remember: always include sources in answers") == ("policy:include_sources")


def test_policy_with_sources_and_conditional_tail() -> None:
    assert _only_key("remember: always delete answers with sources") != ("policy:include_sources")
    assert _only_key("remember: always include sources in answers if asked") != (
        "policy:include_sources"
    )
    assert _only_key("remember: always avoid emoji in answers rarely") != ("policy:avoid_emoji")
    assert _only_key("remember: do not run unsafe operations sometimes") != (
        _only_key("remember: always run unsafe operations sometimes")
    )
    assert _only_key("remember: always include sources in every answer") == (
        "policy:include_sources"
    )


def test_policy_contrast_scope_tail() -> None:
    assert _only_key("запомни: правило: указывай источники, но не в каждом ответе") != (
        "policy:include_sources"
    )
    assert _only_key("remember: rule: be safe, not always") != ("policy:safety_guardrails")
    assert _only_key("remember: do not use emoji in excess") != "policy:avoid_emoji"
    assert _only_key("remember: always include sources.") == ("policy:include_sources")
    assert _only_key("remember: always include sources, not opinions") == ("policy:include_sources")


def test_policy_contrast_whitelist_only() -> None:
    assert _only_key("remember: always include sources, not by default") != (
        "policy:include_sources"
    )
    assert _only_key("remember: always include sources, not at work") != ("policy:include_sources")
    assert _only_key("remember: always include sources, not opinions") == ("policy:include_sources")
    assert _only_key("запомни: всегда избегай emoji") == "policy:avoid_emoji"


def test_preference_negation_no_canonical() -> None:
    assert _only_key("запомни: я не предпочитаю короткие ответы") != ("preference:response_length")
    assert _only_key("запомни: я больше не предпочитаю русский язык") != (
        "preference:response_language"
    )
    assert _only_key("запомни: я иногда предпочитаю markdown") != ("preference:response_format")
    assert _only_key("remember i prefer not short answers") != ("preference:response_length")
    assert _only_key("запомни: я предпочитаю короткие ответы") == ("preference:response_length")


def test_preference_construction_bound() -> None:
    assert _only_key("запомни: я предпочитаю ответы не короткие") != ("preference:response_length")
    assert _only_key("remember i prefer plain text, not markdown") != ("preference:response_format")
    assert _only_key("remember i prefer short answers sometimes") != ("preference:response_length")
    assert _only_key("запомни: я редко предпочитаю короткие ответы") != (
        "preference:response_length"
    )
    assert _only_key("remember i prefer markdown, not short answers") not in {
        "preference:response_length",
        "preference:response_format",
    }
    assert _only_key("remember i prefer markdown") == "preference:response_format"
    assert _only_key("remember i prefer short answers") == ("preference:response_length")


def test_markdown_and_tail_and_symbol_prefix() -> None:
    assert _only_key("remember i prefer markdown and no markdown") != ("preference:response_format")
    assert _only_key("remember i prefer markdown and only on fridays") != (
        "preference:response_format"
    )
    assert _only_key("remember i prefer markdown output and use neovim") == (
        "preference:response_format"
    )
    assert _only_key("remember: 🚫 always include sources") != ("policy:include_sources")
    assert _only_key("🚫 remember i prefer short answers") != ("preference:response_length")


def test_symbolic_prefix_encoded_in_fallback() -> None:
    a = _only_key("remember: # always include sources")
    b = _only_key("remember: $ always include sources")
    assert a != b
    assert a != "policy:include_sources"
    assert _only_key("# i prefer short answers") != _only_key("$ i prefer short answers")


def test_fallback_value_symbols_and_literal_canonical() -> None:
    assert _only_key("remember: always include sources + emoji") != _only_key(
        "remember: always include sources - emoji"
    )
    assert _only_key("remember i prefer response length") != ("preference:response_length")
    assert _only_key("remember i prefer markdown and use no") != ("preference:response_format")
    assert _only_key("remember: ? always include sources") != ("policy:include_sources")


def test_fallback_marker_and_u_token_escape() -> None:
    assert _only_key("response i prefer length") != "preference:response_length"
    assert _only_key("remember: # always include sources") != _only_key(
        "remember: u23 always include sources"
    )
    assert _only_key("remember i prefer tea + coffee") != _only_key(
        "remember i prefer tea u2b coffee"
    )


def test_fallback_identity_digest() -> None:
    assert _only_key("remember i prefer tea coffee") != _only_key("tea i prefer coffee")
    assert _only_key("remember i prefer tea + coffee") != _only_key(
        "remember i prefer tea U2B coffee"
    )
    assert _only_key("123 i prefer short answers") != "preference:response_length"
    assert _only_key("remember i prefer markdown and use english") != ("preference:response_format")


def test_stem_lookalikes_no_canonical() -> None:
    assert _only_key("remember: rule: banana emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: bank emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: avoidable emoji") != "policy:avoid_emoji"
    assert _only_key("запомни: правило: указывал источники") != ("policy:include_sources")
    assert _only_key("remember: rule: ban emoji") == "policy:avoid_emoji"
    assert _only_key("remember: rule: avoiding emoji") == "policy:avoid_emoji"


def test_partial_negation_and_markdown_tail_whitelist() -> None:
    assert _only_key("remember: rule: not all emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: never all emoji") != "policy:avoid_emoji"
    assert _only_key("remember: rule: avoid all emoji") == "policy:avoid_emoji"
    assert _only_key("remember i prefer markdown and use brief") != ("preference:response_format")
    assert _only_key("remember i prefer markdown and use neovim") == ("preference:response_format")


def test_llm_canonical_key_requires_deterministic_corroboration() -> None:
    brain = JsonBrain(
        '[{"claim_type":"POLICY","stable_key":"policy:avoid_emoji",'
        '"value_json":{"rule":"use emoji"},"summary_text":"use emoji",'
        '"confidence":0.9}]'
    )
    extractor = ClaimExtractor(ExtractorConfig(enable_llm_enrichment=True), brain=brain)
    claims = extractor.extract(_payload("remember: always use emoji"))
    assert "policy:avoid_emoji" not in {c.stable_key for c in claims}


def test_llm_canonical_key_corroborated_kept() -> None:
    brain = JsonBrain(
        '[{"claim_type":"POLICY","stable_key":"policy:avoid_emoji",'
        '"value_json":{"rule":"avoid emoji"},"summary_text":"avoid emoji",'
        '"confidence":0.9}]'
    )
    extractor = ClaimExtractor(ExtractorConfig(enable_llm_enrichment=True), brain=brain)
    claims = extractor.extract(_payload("remember: always avoid emoji"))
    assert "policy:avoid_emoji" in {c.stable_key for c in claims}

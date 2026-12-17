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
    assert tea.startswith("preference:h_")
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

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import unicodedata
from dataclasses import dataclass

from llm.brain_base import Brain
from shared.canonical_atom_models import Claim, ClaimExtractionInput, ClaimType
from shared.models import JSONValue, LLMMessage

_EXPLICIT_PREFIX = re.compile(r"^\s*(запомни|remember|/remember)\b[:\-\s]*", re.IGNORECASE)
_PREFERENCE_RU = re.compile(r"\b(?:я\s+предпочитаю|предпочитаю)\s+(?P<value>.+)", re.IGNORECASE)
_PREFERENCE_EN = re.compile(r"\b(?:i\s+prefer)\s+(?P<value>.+)", re.IGNORECASE)
# The trigger must end at a word boundary: "do nothing" is not
# "do not", "alwaysomething" is not "always", and a Russian trigger
# stem inside a longer word ("избегайка") is not an imperative.
# Without the boundary the extractor fabricated a policy claim with
# a mangled rule ("hing about emoji").
_POLICY_RU = re.compile(
    r"\b(?P<trigger>не\s+делай(?:те)?(?!\w)|избегай(?:те)?(?!\w)"
    r"|всегда\s+делай(?:те)?(?!\w)|правило[:\s])\s*(?P<rule>.+)",
    re.IGNORECASE,
)
_POLICY_EN = re.compile(
    r"\b(?P<trigger>do\s+not(?!\w)|don['\u2019]?t(?!\w)|always(?!\w)|rule[:\s])"
    r"\s*(?P<rule>.+)",
    re.IGNORECASE,
)

_NON_WORD = re.compile(r"[^a-z0-9]+")
_MULTI_SPACE = re.compile(r"\s+")
_LOGGER = logging.getLogger("SlavikAI.ClaimExtractor")


#: Bounds for LLM-produced claim fields. Extraction output feeds rating and
#: (after approve) curated memory, so an unbounded summary/value or a
#: non-slug stable_key from the model must not reach the aggregator.
MAX_LLM_SUMMARY_CHARS = 500
MAX_LLM_VALUE_JSON_CHARS = 4000
MAX_LLM_VALUE_DEPTH = 8
_DEFAULT_LLM_CONFIDENCE = 0.75
_MAX_LLM_CONFIDENCE = 0.9


@dataclass(frozen=True)
class ExtractorConfig:
    enable_llm_enrichment: bool = False
    llm_max_claims_per_call: int = 6

    def __post_init__(self) -> None:
        if self.llm_max_claims_per_call < 0:
            raise ValueError("llm_max_claims_per_call must be >= 0")


class ClaimExtractor:
    def __init__(
        self,
        config: ExtractorConfig | None = None,
        brain: Brain | None = None,
    ) -> None:
        self._config = config or ExtractorConfig()
        self._brain = brain

    def extract(self, payload: ClaimExtractionInput) -> list[Claim]:
        text = payload.text.strip()
        if not text:
            return []

        is_explicit = False
        explicit_match = _EXPLICIT_PREFIX.match(text)
        if explicit_match is not None:
            is_explicit = True
            text = text[explicit_match.end() :].strip()
            if not text:
                return []

        claims: list[Claim] = []

        preference = _extract_preference(text)
        if preference is not None:
            stable_key = _normalize_stable_key(ClaimType.PREFERENCE, preference.key_hint)
            claims.append(
                _build_claim(
                    claim_type=ClaimType.PREFERENCE,
                    stable_key=stable_key,
                    value_json={"value": preference.value, "raw": text},
                    confidence=0.92 if is_explicit else 0.72,
                    summary_text=f"preference:{stable_key}={preference.value}",
                    is_explicit=is_explicit,
                    payload=payload,
                )
            )

        policy = _extract_policy(text)
        if policy is not None:
            stable_key = _normalize_stable_key(ClaimType.POLICY, policy.key_hint)
            claims.append(
                _build_claim(
                    claim_type=ClaimType.POLICY,
                    stable_key=stable_key,
                    value_json={"rule": policy.value, "raw": text},
                    confidence=0.95 if is_explicit else 0.7,
                    summary_text=f"policy:{stable_key}={policy.value}",
                    is_explicit=is_explicit,
                    payload=payload,
                )
            )

        # fallback explicit capture: deterministic fact claim
        if is_explicit and not claims:
            normalized = _normalize_text(text)
            stable_key = _normalize_stable_key(ClaimType.FACT, normalized, identity_text=normalized)
            claims.append(
                _build_claim(
                    claim_type=ClaimType.FACT,
                    stable_key=stable_key,
                    value_json={"text": text},
                    confidence=0.65,
                    summary_text=f"fact:{stable_key}",
                    is_explicit=True,
                    payload=payload,
                )
            )

        if self._should_run_llm_enrichment(is_explicit):
            claims = _merge_claims(
                claims,
                self._llm_extract_claims(text=text, payload=payload),
            )

        return _dedupe_claims(claims)

    def _should_run_llm_enrichment(self, is_explicit: bool) -> bool:
        return bool(is_explicit and self._config.enable_llm_enrichment and self._brain is not None)

    def _llm_extract_claims(
        self,
        *,
        text: str,
        payload: ClaimExtractionInput,
    ) -> list[Claim]:
        if self._brain is None:
            return []
        prompt = (
            "Извлеки только явно запоминаемые факты из текста пользователя.\n"
            "Верни JSON-массив объектов. Схема объекта:\n"
            "{"
            '"claim_type":"PREFERENCE|POLICY|FACT|GOAL|CONSTRAINT|DECISION|ENVIRONMENT",'
            '"stable_key":"type:short_ascii_key",'
            '"value_json":{"text":"..."},'
            '"summary_text":"краткое описание",'
            '"confidence":0.0'
            "}.\n"
            "Если фактов нет, верни []. Не добавляй пояснений.\n\n"
            f"Текст:\n{text}"
        )
        try:
            result = self._brain.generate([LLMMessage(role="user", content=prompt)])
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning("llm_claim_extract_failed: %s", exc)
            return []
        return self._parse_llm_claims(result.text, payload=payload)[
            : self._config.llm_max_claims_per_call
        ]

    def _parse_llm_claims(
        self,
        raw: str,
        *,
        payload: ClaimExtractionInput,
    ) -> list[Claim]:
        try:
            parsed = json.loads(
                _strip_json_code_fence(raw),
                object_pairs_hook=_object_without_duplicates,
            )
        except ValueError as exc:
            _LOGGER.warning("llm_claim_json_invalid: %s", exc)
            return []
        if not isinstance(parsed, list):
            return []

        claims: list[Claim] = []
        for item in parsed:
            if not isinstance(item, dict):
                continue
            try:
                claim = _claim_from_llm_item(item, payload=payload)
            except ValueError as exc:
                # One malformed model item must not lose the rest of the
                # extraction (or the deterministic claims merged later).
                _LOGGER.warning("llm_claim_item_invalid: %s", exc)
                continue
            if claim is not None:
                claims.append(claim)
        return claims


@dataclass(frozen=True)
class _ExtractedValue:
    key_hint: str
    value: str


def _enc(text: str) -> str:
    """Encode symbols as codepoint tokens so slug normalization
    cannot collapse distinct symbolic prefixes into one key.
    Literal u<hex> words are escaped so they cannot collide
    with an encoded symbol."""
    out = []
    for token in re.split(r"(\s+)", text):
        if not token or token.isspace():
            out.append(token)
        elif re.fullmatch(r"u[0-9a-f]+", token):
            out.append("x" + token)
        else:
            out.append("".join(c if c.isalnum() else f" u{ord(c):x} " for c in token))
    return "".join(out)


def _digest(*parts: str) -> str:
    return "h" + hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def _extract_preference(text: str) -> _ExtractedValue | None:
    match = _PREFERENCE_RU.search(text)
    if match is None:
        match = _PREFERENCE_EN.search(text)
    if match is None:
        return None
    value = _normalize_text(match.group("value"))
    if not value:
        return None
    # Negated/qualified preference ("я не предпочитаю…", "иногда
    # предпочитаю…", "i prefer not…") must not mint the canonical
    # directed key of the affirmative preference.
    prefix = text[: match.start()].lower()
    _allowed = {"запомни", "remember", "я", "i", "please", "пожалуйста"}
    if (
        re.search(r"[\d_]", prefix)
        or re.search(r"[^\w\s.,!:;\-—()]", prefix)
        or any(w not in _allowed for w in re.findall(r"[^\W\d_]+", prefix))
    ):
        return _ExtractedValue(
            key_hint=f"raw {_enc(prefix)} {_enc(value)} {_digest(prefix, value)}", value=value
        )
    if re.search(
        r"\bне\b|\bnot\b|\bnever\b|\bno longer\b|больше не|иногда"
        r"|\bsometimes\b|\busually\b|обычно|\bif\b|\bесли\b",
        prefix,
    ) or re.match(r"(?:не|not|no)\b", value.lower()):
        return _ExtractedValue(
            key_hint=f"raw {_enc(prefix)} not {_enc(value)} {_digest(prefix, value)}", value=value
        )
    key_hint = _preference_key_hint(value)
    return _ExtractedValue(key_hint=key_hint, value=value)


def _extract_policy(text: str) -> _ExtractedValue | None:
    match = _POLICY_RU.search(text)
    if match is None:
        match = _POLICY_EN.search(text)
    if match is None:
        return None
    value = _normalize_text(match.group("rule"))
    if not value:
        return None
    key_hint = _policy_key_hint(
        value,
        _policy_polarity(match.group("trigger"), value, text[: match.start()]),
        text[: match.start()],
    )
    return _ExtractedValue(key_hint=key_hint, value=value)


def _policy_polarity(trigger: str, value: str, prefix: str = "") -> str:
    """Effective polarity of a policy rule toward its topic.

    Trigger polarity ("не делай"/"do not" vs "всегда делай"/"always")
    is flipped by inner markers: "always avoid emoji" is negative
    toward emoji, "do not avoid emoji" affirmative, "always include
    no sources" / "всегда делай без источников" negative toward
    sources. A neutral "правило:"/"rule:" defers to markers inside
    the rule. Canonical keys are minted only on matching polarity.
    """
    trigger_lower = " ".join(trigger.lower().split())
    if trigger_lower.startswith(("не ", "избегай", "do not", "don")):
        base = "negative"
    elif trigger_lower.startswith(("всегда", "always")):
        base = "affirmative"
    else:
        base = "neutral"
    if re.search(
        r"не\s+всегда|not\s+always|never\s+always|not\s+necessarily|не\s+обязательно",
        prefix.lower() + " " + trigger_lower + " " + value.lower(),
    ) or (
        trigger_lower.startswith(("всегда", "always"))
        and re.search(r"(?:\bне|\bnot)\s*$", prefix.lower())
    ):
        # "не всегда делай" / "not always include" is neither the
        # affirmative policy nor its negation -- mint no canonical.
        return "neutral"
    # Negation immediately before the trigger ("не избегай emoji",
    # where the regex matched only "избегай") flips it.
    if trigger_lower.startswith("избегай") and re.search(
        r"(?:\bне|\bdo\s+not|\bdon['\u2019]?t)\s*$", prefix.lower()
    ):
        base = {"negative": "affirmative", "affirmative": "negative"}.get(base, base)
    _contrast = re.split(r",\s*(?:not|а не|но не)\b", value.lower(), maxsplit=1)
    lower = (
        _contrast[0]
        if len(_contrast) == 1
        or re.fullmatch(
            r"\s*(?:opinions?|sorry|plain text|text|words?|мнения|текст|слова)\s*", _contrast[1]
        )
        else value.lower()
    )
    lower = re.sub(
        r"without (?:any )?exceptions?|with no exceptions?|no exceptions?"
        r"|без (?:единого )?исключени\w*"
        r"|without fail|no matter what|no doubt|без сомнени\w*",
        "",
        lower,
    )
    inner_avoid = bool(
        re.search(
            r"\b(?:avoid(?:s|ing)?|forbid(?:s|ding)?|forbidden|ban(?:s|ning)?|omit(?:s|ting)?|skip(?:s|ping)?|ignore(?:s)?|ignoring|exclude(?:s)?|excluding|drop(?:s|ping)?|remove(?:s)?|removing|disregard(?:s|ing)?|bypass(?:es|ing)?)\b"
            r"|\b(?:избегай(?:те)?|избегать|запрещай(?:те)?|запрещено|игнорируй(?:те)?|игнорировать|пропускай(?:те)?|убирай(?:те)?|исключай(?:те)?|обходи(?:те)?)\b"
            r"|\bleave\s+out\b",
            lower,
        )
    )
    inner_negation = bool(
        re.search(
            r"(?:\bне\b|\bбез\b|\bникогда\b|\bнельзя\b|\bnever\b|\bno\b|"
            r"\bnot\b|\bwithout\b|\b(?:do|does|is|are|wo|ca|should|would|could|did|has|have|must|need)n['\u2019]?t\b|\bdoes\s+not\b|\bdo\s+not\b|\bневажн\w*|\bненужн\w*|\bнеобязательн\w*|\bлишн\w*|\boptional\b|\bunnecessary\b|\birrelevant\b|\bain['\u2019]?t\b)",
            lower,
        )
    )
    if inner_avoid and inner_negation:
        # "rule: do not avoid emoji" -- negation of avoid is
        # affirmative toward the topic; triple negation is not guessed.
        return "neutral"
    if inner_avoid:
        if base == "affirmative":
            return "negative"
        if base == "negative":
            # "do not avoid X" is permission, not an obligation.
            return "neutral"
        return "negative"
    if inner_negation:
        # Affirmative/neutral rule negating its topic; a negative
        # trigger plus inner negation is a double negation we do
        # not guess at -- neutral mints no canonical key.
        return "neutral" if base == "negative" else "negative"
    if base != "neutral":
        return base
    if re.search(
        r"\b(всегда|always|include|cite|add|required|must"
        r"|обязательн\w*|with sources|с источниками"
        r"|указывай(?:те)?|укажи(?:те)?|добавляй(?:те)?|"
        r"приводи(?:те)?|используй(?:те)?|использовать)\b",
        lower,
    ):
        return "affirmative"
    return "neutral"


def _preference_key_hint(value: str) -> str:
    lower = value.lower().strip().rstrip(".!")
    # Construction-bound minting only: the whole value must be the
    # tied construction. "ответы не короткие", "plain text, not
    # markdown", "short answers sometimes" do not mint.
    if re.fullmatch(
        r"(?:короткие|краткие|коротких) ответы|ответы (?:короткие|короче)"
        r"|коротко|кратко|(?:short|shorter|concise|brief)(?: answers?| replies| responses?)?"
        r"|answers? (?:short|brief)",
        lower,
    ):
        return "response_length"
    if re.fullmatch(
        r"(?:русский|английский)(?: язык| ответы)?|(?:russian|english)"
        r"(?: language| answers?| replies)?|на русском|на английском"
        r"|по-русски|in (?:russian|english)(?: please)?"
        r"|(?:русский|english)(?:,? пожалуйста|,? please)?",
        lower,
    ):
        return "response_language"
    if re.fullmatch(
        r"markdown(?: output| format)?"
        r"(?: and (?:use|using) (?:neovim|vim|emacs|vscode|nano|helix))?",
        lower,
    ):
        return "response_format"
    return f"raw {_enc(value)} {_digest(value)}"


def _policy_key_hint(value: str, polarity: str, prefix: str = "") -> str:
    lower = value.lower().rstrip(".!")
    # Contrast tail ("include sources, not opinions") and idioms
    # ("without fail", "no matter what") do not govern the topic.
    _contrast = re.split(r",\s*(?:not|а не|но не)\b", lower, maxsplit=1)
    if len(_contrast) == 1 or re.fullmatch(
        r"\s*(?:opinions?|sorry|plain text|text|words?|мнения|текст|слова)\s*", _contrast[1]
    ):
        lower = _contrast[0]
    lower = re.sub(r"without fail|no matter what|no doubt|без сомнени\w*", "", lower)
    if re.search(
        r"\bnot only\b|не только|\bnot \w+ but\b|\bне \w+ а\b"
        r"|too many|is too much|\byou may\b|feel free|\bможно\b|\bможешь\b",
        lower,
    ):
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    if re.search(
        r"\bforbidden\b|\bwrong\b|\bnobody\b|запрещено|неправильно"
        r"|\byou can\b|it is okay|\boptionally\b"
        r"|if you (?:want|like|wish|feel like it)|whenever you"
        r"|as you wish|at your discretion|по желанию|если хочешь"
        r"|разрешено|\bprohibited\b|\bmistake\b|bad idea"
        r"|\bnonsense\b|\bfoolish\b|\bdisallowed\b"
        r"|\bunacceptable\b|ошибка|недопустимо"
        r"|(?:emojis?|sources?|unsafe)[-\u2010-\u2015\s](?:free|less)\b",
        lower,
    ):
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    if re.search(r"[^\w\s.,!:;\-—()]", prefix):
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    prefix_words = [
        word
        for word in re.findall(r"\w+", prefix.lower())
        if word not in {"please", "пожалуйста", "do", "всегда", "always"}
    ]
    if prefix_words:
        # Matrix/permission scope before the trigger ("it is
        # forbidden to always ...") is not a canonical construction.
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    topics = sum(
        bool(pattern)
        for pattern in (
            re.search(r"\bemojis?\b|эмод[зж]", lower),
            re.search(r"\bsources?\b|источник", lower),
            re.search(r"\b(?:un)?safe(?:ty|ly)?\b|безопасн", lower),
        )
    )
    if topics > 1:
        # Polarity is not topic-scoped; a rule mentioning several
        # canonical topics mints none of them.
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    # Construction-bound minting: a canonical key only when a known
    # predicate is syntactically tied to the topic noun. Anything
    # else (other-object negation, unlisted verbs, permission,
    # optional) falls back to a polarity-qualified key.
    if re.search(r"\bemojis?\b|эмод[зж]", lower):
        tied_negative = re.search(
            r"^\s*(?:always\s+|do\s+)?(?:(?:avoid(?:s|ing)?|forbid(?:s|ding)?|forbidden|ban(?:s|ning)?|no)\s+(?:the\s+|all\s+|any\s+|use\s+|using\s+|add\s+)?|(?:never|not)\s+(?:the\s+|any\s+|use\s+|using\s+|add\s+)?)(?:emojis?|эмод\w*)(?:\s+(?:in|on)\s+(?:every\s+)?(?:answers?|replies|responses?)|\s+в\s+(?:каждом\s+)?ответ\w*)?\s*$",
            lower,
        ) or re.search(
            r"^\s*(?:не|без|избегай(?:те)?|избегать|запрещай(?:те)?|запрещено)\s+(?:используй\s+|делай\s+|ставь\s+)?(?:эмод\w*|emoji)(?:\s+(?:in|on)\s+(?:every\s+)?(?:answers?|replies|responses?)|\s+в\s+(?:каждом\s+)?ответ\w*)?\s*$",
            lower,
        )
        plain_use = re.fullmatch(
            r"\s*(?:use|using|add|делай|используй|ставь)?\s*(?:emojis?|эмод\w*)"
            r"(?:\s+(?:in|on)\s+(?:every\s+)?(?:answers?|replies|responses?)|\s+в\s+(?:каждом\s+)?ответ\w*)?\s*",
            lower,
        )
        if tied_negative and polarity == "negative":
            return "avoid_emoji"
        if plain_use and polarity == "negative":
            return "avoid_emoji"
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    if re.search(r"\bsources?\b|источник", lower):
        tied_affirmative = (
            re.search(
                r"^\s*(?:always\s+)?(?:include|cite|add)\s+(?:the\s+|all\s+|any\s+)?sources?\b(?:\s+(?:in|on)\s+(?:every\s+)?(?:answers?|replies|responses?)|\s+в\s+(?:каждом\s+)?ответ\w*)?\s*$",
                lower,
            )
            or re.search(
                r"^\s*(?:указывай(?:те)?|укажи(?:те)?|добавляй(?:те)?|приводи(?:те)?)\s+(?:все\s+)?источник\w*(?:\s+(?:in|on)\s+(?:every\s+)?(?:answers?|replies|responses?)|\s+в\s+(?:каждом\s+)?ответ\w*)?\s*$",
                lower,
            )
            or re.search(
                r"^\s*sources?\s+(?:required|must)\s*$|^\s*источник\w*\s+обязательн\w*\s*$", lower
            )
            or re.search(
                r"^\s*(?:answers?|ответы|делай\s+ответы)\s+(?:with sources|с источниками)\s*$",
                lower,
            )
        )
        if tied_affirmative and polarity == "affirmative":
            return "include_sources"
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    unsafe = (
        re.search(r"\bunsafe\b(?:\s+(?:operations?|actions?|операци\w*))?\s*$", lower)
        or "небезопасн" in lower
    )
    safe = re.search(r"\bsafe(?:ty|ly)?\b", lower) or re.search(r"(?<!не)безопасн", lower)
    if unsafe:
        tied = re.search(
            r"^\s*(?:always\s+)?(?:avoid(?:s|ing)?|forbid(?:s|ding)?|forbidden|no|never)\s+(?:the\s+|all\s+|any\s+)?unsafe\b(?:\s+(?:operations?|actions?|операци\w*))?\s*$",
            lower,
        ) or re.fullmatch(
            r"\s*(?:run|do|делай|выполняй)?\s*(?:unsafe|небезопасн\w*)"
            r"(?:\s+(?:operations?|actions?|операци\w*|действи\w*))?\s*",
            lower,
        )
        if tied and polarity == "negative":
            return "safety_guardrails"
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    if safe:
        explicit = re.fullmatch(
            r"\s*(?:be|act|stay)\s+safe(?:ly)?\s*"
            r"|\s*safety\s+first\s*"
            r"|\s*безопасность\s+прежде(?:\s+всего)?\s*"
            r"|\s*будь\s+безопасн\w*\s*"
            r"|\s*(?:safe|безопасно)\s*",
            lower,
        )
        if explicit and polarity in ("affirmative", "neutral"):
            return "safety_guardrails"
        return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"
    return f"{polarity} {_enc(prefix)} {_enc(value)} {_digest(polarity, prefix, value)}"


def _normalize_stable_key(
    claim_type: ClaimType, raw_key: str, *, identity_text: str | None = None
) -> str:
    key = unicodedata.normalize("NFC", _normalize_text(raw_key).lower())
    ascii_key = key.encode("ascii", errors="ignore").decode("ascii")
    slug = _NON_WORD.sub("_", ascii_key).strip("_")
    # ASCII-путь байт-в-байт как раньше, включая trailing "_" на
    # границе truncation: strip только на hash-ветке ниже.
    slug = _MULTI_SPACE.sub("_", slug)
    truncated = len(slug) > 80
    slug = slug[:80]
    identity = (
        unicodedata.normalize("NFC", _normalize_text(identity_text).lower())
        if identity_text
        else key
    )
    # Не-ASCII буквы раньше вырезались: разные русские факты и
    # предпочтения схлопывались в один *:general (или в общий ASCII
    # остаток смешанного текста) и спорили как contradict по одному
    # ключу. Детерминированный hash исходного текста сохраняет
    # идентичность: тот же текст — тот же ключ, разный — разный.
    # Чисто ASCII ключи не меняются.
    # Значимый не-ASCII контент: буквы/цифры и символы (emoji), но не
    # типографская пунктуация — «кавычки» в ASCII-тексте ключ не меняют.
    if truncated or any(
        not char.isascii() and unicodedata.category(char)[0] not in "PZ" for char in identity
    ):
        digest = hashlib.sha256(identity.encode()).hexdigest()[:16]
        base = slug.strip("_")
        slug = f"{base}_h_{digest}" if base else f"h_{digest}"
    if not slug:
        slug = "general"
    return f"{claim_type.value}:{slug}"


def _build_claim(
    *,
    claim_type: ClaimType,
    stable_key: str,
    value_json: JSONValue,
    confidence: float,
    summary_text: str,
    is_explicit: bool,
    payload: ClaimExtractionInput,
) -> Claim:
    return Claim(
        claim_type=claim_type,
        stable_key=stable_key,
        value_json=value_json,
        confidence=confidence,
        summary_text=summary_text,
        is_explicit=is_explicit,
        source_kind=payload.source_kind,
        source_id=payload.source_id,
        created_at=payload.created_at,
    )


def _normalize_text(value: str) -> str:
    return " ".join(value.strip().split())


def _dedupe_claims(claims: list[Claim]) -> list[Claim]:
    # First claim per stable_key wins: deterministic claims are merged
    # before LLM enrichment, and within one LLM answer the first mention
    # is the model's primary claim. Last-wins would let a repeated key
    # silently replace value/confidence with a later restatement.
    deduped: dict[str, Claim] = {}
    for claim in claims:
        deduped.setdefault(claim.stable_key, claim)
    return list(deduped.values())


def _merge_claims(primary: list[Claim], enrichment: list[Claim]) -> list[Claim]:
    by_key = {claim.stable_key: claim for claim in primary}
    for claim in enrichment:
        if claim.stable_key in by_key:
            continue
        by_key[claim.stable_key] = claim
    return list(by_key.values())


def _object_without_duplicates(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    # LLM output is untrusted: a duplicate "stable_key"/"confidence"/
    # "value_json" must not silently replace the first value.
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate LLM claim key: {key}")
        result[key] = value
    return result


def _strip_json_code_fence(raw: str) -> str:
    text = raw.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    if len(lines) >= 2 and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1]).strip()
    return text


_CANONICAL_KEYS = {
    "policy:avoid_emoji",
    "policy:include_sources",
    "policy:safety_guardrails",
    "preference:response_length",
    "preference:response_language",
    "preference:response_format",
}


def _deterministic_keys(text: str) -> set[str]:
    stripped = text.strip()
    match = _EXPLICIT_PREFIX.match(stripped)
    if match is not None:
        stripped = stripped[match.end() :].strip()
    keys: set[str] = set()
    preference = _extract_preference(stripped)
    if preference is not None:
        keys.add(_normalize_stable_key(ClaimType.PREFERENCE, preference.key_hint))
    policy = _extract_policy(stripped)
    if policy is not None:
        keys.add(_normalize_stable_key(ClaimType.POLICY, policy.key_hint))
    return keys


def _claim_from_llm_item(
    item: dict[object, object],
    *,
    payload: ClaimExtractionInput,
) -> Claim | None:
    raw_type = item.get("claim_type")
    if not isinstance(raw_type, str):
        return None
    try:
        claim_type = ClaimType(raw_type.strip().lower())
    except ValueError:
        return None

    raw_value_json = item.get("value_json")
    parsed_value_json = _json_value_or_none(raw_value_json)
    if parsed_value_json is not None:
        value_json = parsed_value_json
    elif isinstance(raw_value_json, str) and raw_value_json.strip():
        value_json = {"text": raw_value_json.strip()}
    else:
        return None

    raw_summary = item.get("summary_text")
    summary_text = raw_summary.strip() if isinstance(raw_summary, str) else ""
    if not summary_text:
        text_value = value_json.get("text") if isinstance(value_json, dict) else None
        summary_text = text_value if isinstance(text_value, str) and text_value.strip() else ""
    if not summary_text:
        return None

    if len(summary_text) > MAX_LLM_SUMMARY_CHARS:
        return None
    if len(json.dumps(value_json, ensure_ascii=False)) > MAX_LLM_VALUE_JSON_CHARS:
        return None

    raw_stable_key = item.get("stable_key")
    stable_key_hint = raw_stable_key.strip() if isinstance(raw_stable_key, str) else ""
    prefix = f"{claim_type.value}:"
    if stable_key_hint.startswith(prefix):
        stable_key_hint = stable_key_hint[len(prefix) :]
    # Always slug-normalize: a model-supplied key with spaces, uppercase or
    # punctuation would otherwise become a distinct atom identity that
    # deterministic extraction can never reproduce or conflict with.
    stable_key = _normalize_stable_key(claim_type, stable_key_hint or summary_text)
    # A model-supplied canonical key must be corroborated by the
    # deterministic polarity/construction check on the source text;
    # otherwise it would bypass Slice 90 and collide with the real atom.
    if stable_key in _CANONICAL_KEYS and stable_key not in _deterministic_keys(payload.text):
        stable_key = _normalize_stable_key(
            claim_type, f"llm {stable_key_hint} {_digest(payload.text, stable_key)}"
        )

    confidence = _parse_llm_confidence(item.get("confidence"))
    return _build_claim(
        claim_type=claim_type,
        stable_key=stable_key,
        value_json=value_json,
        confidence=confidence,
        summary_text=summary_text,
        is_explicit=True,
        payload=payload,
    )


def _parse_llm_confidence(raw: object) -> float:
    if isinstance(raw, bool):
        return _DEFAULT_LLM_CONFIDENCE
    if isinstance(raw, int | float) and math.isfinite(raw):
        return min(_MAX_LLM_CONFIDENCE, max(0.0, float(raw)))
    # Missing, non-numeric or non-finite (JSON NaN/Infinity, which
    # json.loads accepts) confidence is unknown, not a crash in Claim
    # validation and not maximal confidence.
    return _DEFAULT_LLM_CONFIDENCE


def _json_value_or_none(value: object, *, depth: int = 0) -> JSONValue | None:
    if depth > MAX_LLM_VALUE_DEPTH:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, str | bytes | int | float | bool):
        return value
    if isinstance(value, list | tuple):
        items: list[JSONValue] = []
        for item in value:
            parsed = _json_value_or_none(item, depth=depth + 1)
            if parsed is None and item is not None:
                return None
            items.append(parsed)
        return items
    if isinstance(value, dict):
        obj: dict[str, JSONValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                return None
            parsed = _json_value_or_none(item, depth=depth + 1)
            if parsed is None and item is not None:
                return None
            obj[key] = parsed
        return obj
    return None

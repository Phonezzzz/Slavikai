from __future__ import annotations

from shared.models import JSONValue


def message_content_to_text(value: JSONValue) -> str:
    """Provider message content -> text without fabricating reprs.

    str content passes through; list content (OpenAI parts format)
    joins str parts, dict parts' text fields and refusal parts'
    refusal fields; anything else (None, numbers, dicts) is empty,
    never str(value). A provider refusal is the model's answer text,
    not silence: dropping it turned a refusal into an empty reply.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if not isinstance(text, str):
                    text = item.get("refusal")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def message_to_text(message: dict[str, JSONValue]) -> str:
    """Chat-completions message -> answer text, refusal included.

    OpenAI-style providers put a refusal in ``message.refusal`` with
    empty/null content; surface it as the answer instead of "".
    """
    content = message_content_to_text(message.get("content"))
    if content:
        return content
    refusal = message.get("refusal")
    return refusal if isinstance(refusal, str) else ""

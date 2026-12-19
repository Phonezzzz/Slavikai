from __future__ import annotations

from shared.models import JSONValue


def message_content_to_text(value: JSONValue) -> str:
    """Provider message content -> text without fabricating reprs.

    str content passes through; list content (OpenAI parts format)
    joins str parts and dict parts' text fields; anything else
    (None, numbers, dicts) is empty, never str(value).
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
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""

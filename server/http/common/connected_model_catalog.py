"""Read-only discovery for S1's explicitly qualified native local route.

The runtime model config is the operator's route qualification input. A native
Ollama tag listing can establish that the exact configured model is currently
advertised by that endpoint; it does not requalify model capabilities. Never
probe generic environment/default URLs or other providers in connected mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientSession, ClientTimeout

from llm.ollama_native import native_ollama_route
from llm.strict_json import loads_strict
from llm.types import ModelConfig

_MAX_CATALOG_BYTES = 256 * 1024
_MAX_MODELS = 1024
_MAX_MODEL_ID = 512


@dataclass(frozen=True)
class ConnectedModelCatalog:
    models: tuple[str, ...]
    error: str | None
    status: str
    source: str


def qualified_connected_model(config: ModelConfig | None) -> bool:
    """Use the same native route gate as the S1 at-wire budget guard."""
    return bool(
        config is not None
        and config.base_url is not None
        and native_ollama_route(config, config.base_url)
        and type(config.input_budget_chars) is int
        and config.input_budget_chars > 0
    )


def _unavailable() -> ConnectedModelCatalog:
    return ConnectedModelCatalog(
        (),
        "Каталог квалифицированной локальной модели недоступен.",
        "provider_unavailable",
        "unverified",
    )


def _parse_tags(payload: object) -> tuple[str, ...]:
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise ValueError("invalid native model catalog")
    rows = payload["models"]
    if len(rows) > _MAX_MODELS:
        raise ValueError("native model catalog too large")
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid native model record")
        name, model = row.get("name"), row.get("model")
        chosen = name if name is not None else model
        if (
            not isinstance(chosen, str)
            or not chosen
            or chosen.strip() != chosen
            or len(chosen) > _MAX_MODEL_ID
            or (model is not None and model != chosen)
            or chosen in seen
        ):
            raise ValueError("ambiguous native model record")
        seen.add(chosen)
    return tuple(sorted(seen))


async def discover_connected_model(config: ModelConfig | None) -> ConnectedModelCatalog:
    if not qualified_connected_model(config) or config is None or config.base_url is None:
        return ConnectedModelCatalog(
            (),
            "Квалифицированный локальный маршрут модели не настроен.",
            "models_unavailable",
            "not_checked",
        )
    endpoint = urlsplit(config.base_url)._replace(path="/api/tags").geturl()
    try:
        # Bounded total time/bytes, no credentials from config or environment,
        # no redirect (even to another loopback endpoint), no generation POST.
        async with ClientSession(
            timeout=ClientTimeout(total=5, connect=2, sock_read=3),
            trust_env=False,
            auto_decompress=False,
        ) as client:
            async with client.get(
                endpoint, allow_redirects=False, headers={"Accept-Encoding": "identity"}
            ) as response:
                # This is the upstream HTTP client's response, not an incoming
                # machine request or an outgoing Slavik response. Refuse even
                # duplicate identity encodings; do not decode a provider body.
                encodings = response.headers.getall("Content-Encoding", [])
                if (
                    response.status != 200
                    or response.content_type != "application/json"
                    or len(encodings) > 1
                    or (encodings and encodings[0].lower() != "identity")
                ):
                    return _unavailable()
                buffer = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    if len(buffer) + len(chunk) > _MAX_CATALOG_BYTES:
                        return _unavailable()
                    buffer.extend(chunk)
                tags = _parse_tags(loads_strict(bytes(buffer).decode("utf-8")))
    except (ClientError, TimeoutError, ValueError, UnicodeError, OSError):
        return _unavailable()
    if config.model not in tags:
        return ConnectedModelCatalog(
            (),
            "Квалифицированная модель отсутствует в каталоге исполнителя.",
            "models_unavailable",
            "endpoint",
        )
    return ConnectedModelCatalog((config.model,), None, "ready", "endpoint")

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable, Iterator
from typing import Final

import requests

from config.system_prompts import THINKING_PROMPT
from llm.brain_base import Brain
from llm.cancellation import (
    GenerationCancelled,
    bind_cancellation_resource,
    cancellation_requested,
    iter_cancellable,
    outcome_unknown,
)
from llm.content_text import message_to_text
from llm.retry import (
    ProviderRequestError,
    reject_redirect,
    request_with_retry,
    response_json_or_unknown,
    stream_events_or_unknown,
)
from llm.stream_model import (
    StreamEvent,
    SyncResultTooLarge,
    iter_bounded_stream_lines,
    iter_openai_sse_events,
    stream_events_from_result,
    validate_sync_result,
)
from llm.types import LLMResult, LLMUsage, ModelConfig, ToolSpec, WebSearchEvidence
from llm.usage import parse_reported_usage
from shared.models import JSONValue, LLMMessage

XAI_ENDPOINT: Final[str] = "https://api.x.ai/v1/chat/completions"
XAI_RESPONSES_ENDPOINT: Final[str] = "https://api.x.ai/v1/responses"
DEFAULT_TIMEOUT: Final[int] = 30
logger = logging.getLogger("SlavikAI.XAiBrain")


def _responses_endpoint_for(chat_endpoint: str) -> str:
    normalized = chat_endpoint.rstrip("/")
    if normalized.endswith("/responses"):
        return normalized
    if normalized.endswith("/chat/completions"):
        return f"{normalized.removesuffix('/chat/completions')}/responses"
    if normalized.endswith("/v1"):
        return f"{normalized}/responses"
    if normalized == XAI_ENDPOINT.rstrip("/"):
        return XAI_RESPONSES_ENDPOINT
    return f"{normalized}/responses"


def _responses_input(messages: list[LLMMessage]) -> list[dict[str, JSONValue]]:
    return [{"role": message.role, "content": message.content} for message in messages]


def _extract_responses_text(data: dict[str, JSONValue]) -> str:
    output_text_raw = data.get("output_text")
    if isinstance(output_text_raw, str) and output_text_raw:
        return output_text_raw

    parts: list[str] = []
    output_raw = data.get("output")
    if isinstance(output_raw, list):
        for item in output_raw:
            if not isinstance(item, dict):
                continue
            item_output_text = item.get("output_text")
            if isinstance(item_output_text, str):
                parts.append(item_output_text)
            content_raw = item.get("content")
            if isinstance(content_raw, list):
                for block in content_raw:
                    if isinstance(block, str):
                        parts.append(block)
                        continue
                    if not isinstance(block, dict):
                        continue
                    text_raw = block.get("text")
                    if isinstance(text_raw, str):
                        parts.append(text_raw)
    return "".join(parts)


def _extract_usage(data: dict[str, JSONValue]) -> LLMUsage | None:
    usage_block = data.get("usage")
    if not isinstance(usage_block, dict):
        return None
    normalized: dict[str, JSONValue] = {
        "prompt_tokens": usage_block.get("prompt_tokens", usage_block.get("input_tokens")),
        "completion_tokens": usage_block.get("completion_tokens", usage_block.get("output_tokens")),
        "total_tokens": usage_block.get("total_tokens"),
    }
    # Cache details не теряем при нормализации input/output -> prompt/completion.
    for key in ("prompt_tokens_details", "input_tokens_details"):
        if key in usage_block:
            normalized[key] = usage_block[key]
    return parse_reported_usage(normalized, provider="xai")


def _extract_citations(data: dict[str, JSONValue]) -> list[JSONValue] | None:
    citations_raw = data.get("citations")
    if not isinstance(citations_raw, list):
        return None
    return list(citations_raw)


def _append_xai_citation_candidate(
    citations: list[JSONValue],
    candidate: JSONValue,
) -> None:
    if isinstance(candidate, str) and candidate.strip():
        citations.append(candidate)
        return
    if not isinstance(candidate, dict):
        return
    direct_url = candidate.get("url")
    if isinstance(direct_url, str) and direct_url.strip():
        citations.append(candidate)
        return
    for key in ("web_citation", "x_citation", "source"):
        nested = candidate.get(key)
        if not isinstance(nested, dict):
            continue
        nested_url = nested.get("url")
        if isinstance(nested_url, str) and nested_url.strip():
            citations.append(nested)
            return


def _extract_xai_citation_urls(data: dict[str, JSONValue]) -> list[JSONValue]:
    citations: list[JSONValue] = []
    top_level_citations = data.get("citations")
    if isinstance(top_level_citations, list):
        for citation in top_level_citations:
            _append_xai_citation_candidate(citations, citation)

    output_raw = data.get("output")
    if not isinstance(output_raw, list):
        return citations
    for item in output_raw:
        if not isinstance(item, dict):
            continue
        action_raw = item.get("action")
        if isinstance(action_raw, dict):
            sources_raw = action_raw.get("sources")
            if isinstance(sources_raw, list):
                for source in sources_raw:
                    _append_xai_citation_candidate(citations, source)
        content_raw = item.get("content")
        if not isinstance(content_raw, list):
            continue
        for block in content_raw:
            if not isinstance(block, dict):
                continue
            annotations_raw = block.get("annotations")
            if not isinstance(annotations_raw, list):
                continue
            for annotation in annotations_raw:
                _append_xai_citation_candidate(citations, annotation)
    return citations


_WEB_SEARCH_TOKEN = re.compile(r"(?<![a-z0-9_])web_search(?:_calls?)?(?![a-z0-9_])")


def _xai_tool_name_matches(value: JSONValue) -> bool:
    # Evidence must be the web_search token itself (web_search,
    # web_search_call, web_search_calls), not a substring of another
    # name such as not_web_search or web_search_disabled.
    return isinstance(value, str) and _WEB_SEARCH_TOKEN.search(value.lower()) is not None


def _xai_server_side_usage_seen(data: dict[str, JSONValue]) -> bool:
    usage_raw = data.get("server_side_tool_usage")
    if isinstance(usage_raw, dict):
        for key, value in usage_raw.items():
            if not _xai_tool_name_matches(key):
                continue
            # Any positive entry is evidence; a zero/false/empty
            # entry does not veto a later positive one.
            if isinstance(value, bool):
                if value:
                    return True
            elif isinstance(value, int | float):
                if value > 0:
                    return True
            elif isinstance(value, list | dict):
                if len(value) > 0:
                    return True
    if isinstance(usage_raw, list):
        for item in usage_raw:
            if _xai_tool_name_matches(item):
                return True
            if not isinstance(item, dict):
                continue
            if _xai_tool_name_matches(item.get("type")) or _xai_tool_name_matches(item.get("name")):
                return True
    return False


def _xai_tool_calls_seen(data: dict[str, JSONValue]) -> bool:
    tool_calls_raw = data.get("tool_calls")
    if not isinstance(tool_calls_raw, list):
        return False
    for item in tool_calls_raw:
        if not isinstance(item, dict):
            continue
        if _xai_tool_name_matches(item.get("type")) or _xai_tool_name_matches(item.get("name")):
            return True
        function_raw = item.get("function")
        if isinstance(function_raw, dict) and _xai_tool_name_matches(function_raw.get("name")):
            return True
    return False


def _xai_web_search_tool_call_seen(data: dict[str, JSONValue]) -> bool:
    output_raw = data.get("output")
    if isinstance(output_raw, list):
        for item in output_raw:
            if not isinstance(item, dict):
                continue
            if _xai_tool_name_matches(item.get("type")) or _xai_tool_name_matches(item.get("name")):
                return True
    if _xai_tool_calls_seen(data):
        return True
    return _xai_server_side_usage_seen(data)


def _xai_output_item_types(data: dict[str, JSONValue]) -> list[str]:
    output_raw = data.get("output")
    if not isinstance(output_raw, list):
        return []
    item_types: list[str] = []
    for item in output_raw:
        if not isinstance(item, dict):
            continue
        type_raw = item.get("type")
        if isinstance(type_raw, str):
            item_types.append(type_raw)
    return item_types


def _has_server_side_tool_usage(data: dict[str, JSONValue]) -> bool:
    usage_raw = data.get("server_side_tool_usage")
    if isinstance(usage_raw, dict | list):
        return len(usage_raw) > 0
    return usage_raw is not None


def _has_top_level_citations(data: dict[str, JSONValue]) -> bool:
    citations_raw = data.get("citations")
    if isinstance(citations_raw, list):
        return len(citations_raw) > 0
    return citations_raw is not None


def _has_xai_web_search_evidence(
    *,
    tool_call_seen: bool,
    citations_count: int,
) -> bool:
    return tool_call_seen or citations_count > 0


class XAiBrain(Brain):
    """Клиент xAI, совместимый с интерфейсом Brain."""

    def __init__(
        self,
        api_key: str | None,
        default_config: ModelConfig,
        api_key_provider: Callable[[], str | None] | None = None,
    ) -> None:
        # Bounded credential handle: raw key never stored, env
        # fallback must not refill it; handle re-gates per request.
        self._api_key_provider = api_key_provider
        self.api_key = (
            None if api_key_provider is not None else (api_key or os.getenv("XAI_API_KEY"))
        )
        self.default_config = default_config
        self.base_url = default_config.base_url or os.getenv("XAI_API_URL") or XAI_ENDPOINT

    def _current_api_key(self) -> str | None:
        if self._api_key_provider is not None:
            return self._api_key_provider()
        return self.api_key

    def _resolve_config(self, override: ModelConfig | None) -> ModelConfig:
        if override:
            return override
        return self.default_config

    def _build_headers(self, config: ModelConfig) -> dict[str, str]:
        api_key = self._current_api_key()
        if not api_key:
            raise RuntimeError("Не задан xAI API key (env XAI_API_KEY).")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        headers.update(config.extra_headers)
        return headers

    def _build_chat_payload(
        self, messages: list[LLMMessage], cfg: ModelConfig, *, stream: bool
    ) -> dict[str, JSONValue]:
        payload: dict[str, JSONValue] = {
            "model": cfg.model,
            "messages": [
                message.to_provider_dict() for message in self._inject_system(messages, cfg)
            ],
            "temperature": cfg.temperature,
        }
        if stream:
            payload["stream"] = True
        if cfg.max_tokens is not None:
            payload["max_tokens"] = cfg.max_tokens
        if cfg.top_p is not None:
            payload["top_p"] = cfg.top_p
        return payload

    def _build_responses_payload(
        self, messages: list[LLMMessage], cfg: ModelConfig
    ) -> dict[str, JSONValue]:
        return {
            "model": cfg.model,
            "input": _responses_input(self._inject_system(messages, cfg)),
            "tools": [{"type": "web_search"}],
            "include": ["web_search_call.action.sources"],
        }

    def prepare_provider_payload(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        *,
        stream: bool = False,
    ) -> dict[str, JSONValue] | None:
        if tools:
            return None
        cfg = self._resolve_config(config)
        if cfg.web_search_enabled:
            return self._build_responses_payload(messages, cfg)
        return self._build_chat_payload(messages, cfg, stream=stream)

    def generate(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
    ) -> LLMResult:
        if tools:
            raise RuntimeError("xAI provider supports web_search only, not generic native tools.")
        cfg = self._resolve_config(config)
        if cfg.web_search_enabled:
            return self._generate_with_responses_web_search(messages, cfg)

        payload = self._build_chat_payload(messages, cfg, stream=False)

        response = request_with_retry(
            lambda: requests.post(
                self.base_url,
                json=payload,
                headers=self._build_headers(cfg),
                timeout=DEFAULT_TIMEOUT,
                stream=True,
                allow_redirects=False,
            ),
            provider="xai",
        )
        data_json = response_json_or_unknown(response, provider="xai")
        if not isinstance(data_json, dict):
            raise RuntimeError("Некорректный ответ xAI.")
        data: dict[str, JSONValue] = data_json
        choices_raw = data.get("choices")
        if not isinstance(choices_raw, list) or not choices_raw:
            raise RuntimeError("Пустой или некорректный ответ xAI.")
        first_choice = choices_raw[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("Некорректный формат choices.")
        message_raw = first_choice.get("message")
        if not isinstance(message_raw, dict):
            raise RuntimeError("Некорректный формат message.")
        content = message_to_text(message_raw)
        reasoning_raw = message_raw.get("reasoning")
        reasoning = (
            str(reasoning_raw).strip()
            if isinstance(reasoning_raw, str) and reasoning_raw.strip()
            else None
        )

        usage = _extract_usage(data)
        try:
            validate_sync_result(content, reasoning, [])
        except SyncResultTooLarge as exc:
            raise RuntimeError(str(exc)) from exc

        return LLMResult(text=content, reasoning=reasoning, usage=usage, raw=data)

    def _generate_with_responses_web_search(
        self,
        messages: list[LLMMessage],
        cfg: ModelConfig,
        cancellation_token: asyncio.Event | None = None,
    ) -> LLMResult:
        payload = self._build_responses_payload(messages, cfg)
        endpoint = _responses_endpoint_for(self.base_url)
        logger.debug(
            "xai_web_search_request",
            extra={
                "provider": cfg.provider,
                "model": cfg.model,
                "web_required": True,
                "web_mode": "xai_native",
                "endpoint": endpoint,
                "tools_sent": ["web_search"],
            },
        )
        if cancellation_requested(cancellation_token):
            raise GenerationCancelled("xAI Responses request cancelled")
        try:
            if cancellation_token is None:
                response = request_with_retry(
                    lambda: requests.post(
                        endpoint,
                        json=payload,
                        headers=self._build_headers(cfg),
                        timeout=DEFAULT_TIMEOUT,
                        stream=True,
                        allow_redirects=False,
                    ),
                    provider="xai",
                )
            else:
                response = request_with_retry(
                    lambda: requests.post(
                        endpoint,
                        json=payload,
                        headers=self._build_headers(cfg),
                        timeout=DEFAULT_TIMEOUT,
                        stream=True,
                        allow_redirects=False,
                    ),
                    provider="xai",
                    stop_requested=cancellation_token.is_set,
                )
            with bind_cancellation_resource(cancellation_token, response):
                data_json = response_json_or_unknown(response, provider="xai")
        except Exception as exc:
            if isinstance(exc, ProviderRequestError) and exc.outcome_unknown:
                raise
            if outcome_unknown(exc):
                # Чтение тела вне request_with_retry: обрыв после отправки
                # не маскируется отменой.
                raise
            if cancellation_requested(cancellation_token):
                raise GenerationCancelled("xAI Responses request cancelled") from exc
            raise
        if not isinstance(data_json, dict):
            raise RuntimeError("Некорректный ответ xAI Responses API.")
        data: dict[str, JSONValue] = data_json
        content = _extract_responses_text(data)
        if not content:
            raise RuntimeError("Пустой или некорректный ответ xAI Responses API.")
        try:
            validate_sync_result(content, None, [])
        except SyncResultTooLarge as exc:
            raise RuntimeError(str(exc)) from exc
        citations = _extract_citations(data)
        evidence_citations = _extract_xai_citation_urls(data)
        citations_count = len(evidence_citations)
        tool_call_seen = _xai_web_search_tool_call_seen(data)
        evidence_seen = _has_xai_web_search_evidence(
            tool_call_seen=tool_call_seen,
            citations_count=citations_count,
        )
        evidence = WebSearchEvidence(
            requested=True,
            executed=evidence_seen,
            provider="xai_native",
            tool_call_seen=tool_call_seen,
            citations_count=citations_count,
            local_result_seen=False,
            error=None if evidence_seen else "xAI response contained no web search evidence",
        )
        logger.debug(
            "xai_web_search_response",
            extra={
                "provider": cfg.provider,
                "model": cfg.model,
                "web_required": True,
                "web_mode": "xai_native",
                "endpoint": endpoint,
                "tools_sent": ["web_search"],
                "tool_call_seen": evidence.tool_call_seen,
                "citations_count": evidence.citations_count,
                "local_result_seen": evidence.local_result_seen,
                "output_item_types": _xai_output_item_types(data),
                "has_top_level_citations": _has_top_level_citations(data),
                "has_server_side_tool_usage": _has_server_side_tool_usage(data),
                "extracted_source_count": citations_count,
                "error": evidence.error,
            },
        )
        return LLMResult(
            text=content,
            usage=_extract_usage(data),
            raw=data,
            citations=citations,
            web_search_evidence=evidence,
        )

    def generate_cancellable(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        *,
        cancellation_token: asyncio.Event,
    ) -> LLMResult:
        """Cancellable contour for the non-streaming xAI Responses web-search API."""
        cfg = self._resolve_config(config)
        if not cfg.web_search_enabled:
            raise RuntimeError("generate_cancellable is reserved for xAI web search.")
        return self._generate_with_responses_web_search(
            messages,
            cfg,
            cancellation_token,
        )

    def generate_stream_events(
        self,
        messages: list[LLMMessage],
        config: ModelConfig | None = None,
        tools: list[ToolSpec] | None = None,
        cancellation_token: asyncio.Event | None = None,
    ) -> Iterator[StreamEvent]:
        if cancellation_requested(cancellation_token):
            yield from iter_cancellable((), cancellation_token=cancellation_token)
            return
        if tools:
            raise RuntimeError("xAI provider supports web_search only, not generic native tools.")
        cfg = self._resolve_config(config)
        if cfg.web_search_enabled:
            result = self.generate(messages, config=cfg)
            # Результат завершён и известен: replay не labelled cancelled.
            yield from stream_events_from_result(result)
            return

        headers = self._build_headers(cfg)
        payload = self._build_chat_payload(messages, cfg, stream=True)

        response = requests.post(
            self.base_url,
            json=payload,
            headers=headers,
            timeout=DEFAULT_TIMEOUT,
            stream=True,
            allow_redirects=False,
        )
        with bind_cancellation_resource(cancellation_token, response):
            response.raise_for_status()
            reject_redirect(response)
            yield from iter_cancellable(
                stream_events_or_unknown(
                    iter_openai_sse_events(
                        iter_bounded_stream_lines(response.iter_content(chunk_size=65536)),
                        provider="xai",
                    ),
                    provider="xai",
                    status_code=response.status_code,
                ),
                cancellation_token=cancellation_token,
            )

    def _inject_system(self, messages: list[LLMMessage], config: ModelConfig) -> list[LLMMessage]:
        system_messages: list[LLMMessage] = []
        if config.thinking_enabled:
            system_messages.append(LLMMessage(role="system", content=THINKING_PROMPT))
        if config.system_prompt:
            system_messages.append(LLMMessage(role="system", content=config.system_prompt))
        if not system_messages:
            return messages
        return [*system_messages, *messages]

from __future__ import annotations

from collections.abc import Callable

from llm.brain_base import Brain
from llm.capabilities import NativeToolQualification
from llm.chatgpt_plan import ChatGPTPlan, ChatGPTPlanError
from llm.chatgpt_plan_brain import ChatGPTPlanBrain
from llm.deepseek_brain import DeepSeekBrain
from llm.inception_brain import InceptionBrain
from llm.local_http_brain import LocalHttpBrain
from llm.openrouter_brain import OpenRouterBrain
from llm.types import ModelConfig, is_chatgpt_plan_provider, is_custom_provider_id
from llm.xai_brain import XAiBrain


def create_brain(
    config: ModelConfig,
    api_key: str | None = None,
    *,
    api_key_provider: Callable[[], str | None] | None = None,
    qualification: NativeToolQualification | None = None,
    chatgpt_plan: ChatGPTPlan | None = None,
    principal: str | None = None,
) -> Brain:
    # With a bounded credential handle (ADR-0007) neither the passed
    # key nor the embedded config key is materialized into the brain:
    # the handle re-gates delegation on every provider request.
    resolved_key = None if api_key_provider is not None else (api_key or config.api_key)
    if is_chatgpt_plan_provider(config.provider):
        if chatgpt_plan is None or principal is None:
            raise ChatGPTPlanError(
                "chatgpt_plan_unavailable",
                "Подключение подписки ChatGPT недоступно для этой сессии.",
                status=503,
            )
        return ChatGPTPlanBrain(chatgpt_plan, principal, config)
    if config.provider == "openrouter":
        return OpenRouterBrain(
            api_key=resolved_key, default_config=config, api_key_provider=api_key_provider
        )
    if config.provider == "xai":
        return XAiBrain(
            api_key=resolved_key, default_config=config, api_key_provider=api_key_provider
        )
    if config.provider == "local":
        return LocalHttpBrain(
            default_config=config,
            base_url=config.base_url,
            api_key=resolved_key,
            api_key_provider=api_key_provider,
        )
    if config.provider == "inception":
        return InceptionBrain(
            api_key=resolved_key, default_config=config, api_key_provider=api_key_provider
        )
    if config.provider == "deepseek":
        return DeepSeekBrain(
            api_key=resolved_key, default_config=config, api_key_provider=api_key_provider
        )
    if config.base_url:
        # Base URL не разрешает инструменты. Формат custom ID допускает только
        # подключение Chat-адаптера, а не подтверждает capabilities модели.
        if not is_custom_provider_id(config.provider):
            raise ValueError(f"Неизвестный провайдер модели: {config.provider}")
        return LocalHttpBrain(
            default_config=config,
            base_url=config.base_url,
            api_key=resolved_key,
            native_tools=False,
            qualification=qualification,
            api_key_provider=api_key_provider,
        )
    raise ValueError(f"Неизвестный провайдер модели: {config.provider}")

"""Private fixture capture: full candidate UI payload size, NO real inference."""

from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from config.http_server_config import HttpAuthConfig
from core.task_run_storage import TaskRunStore
from executor.device import DeviceExecutor
from executor.files import root_identity
from executor.processes import QualifiedRunner
from llm.prompt_budget import measure_provider_payload
from llm.types import ModelConfig
from server.connected_executor import ConnectedExecutorRouter, DeviceRegistration
from server.http.app import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from shared.executor_protocol import ExecutorBinding
from shared.models import ToolResult

GOAL = """Изучи учебный Python-репозиторий в закреплённой рабочей области.
Разберись с поведением существующего CLI, найди подходящий модуль, устрани
дефект обработки входных данных, сохрани совместимость с исходным контрактом.
Добавь регрессионные тесты, запусти штатный make check, проверь diff и создай
локальный Git commit. Данные и тестовые образцы не перезаписывать, существующие
тесты и инструкцию README не менять. Никаких сетевых вызовов, сторонних
зависимостей, удаления чужих файлов или push. Если встретишь большой файл
или лог, используй выборочный поиск, диапазоны чтения и явные указатели.
Покажи фактический результат, код выхода проверок и точный локальный commit.
Не выдумывай успешность. Это только безопасная синтетическая задача измерения."""


class CapabilityOnlyRunner:
    """Synthetic qualified-advertisement control, explicitly NOT process proof."""

    def __init__(self, root, principal_id):
        self.root = root
        self.principal_id = principal_id
        self.root_inode = root_identity(root)
        self.profile = SimpleNamespace(command_revision="synthetic-schema-only")
        self.artifact = None  # Artifact execution deliberately not advertised.

    def available(self):
        return True

    def capabilities(self):
        return QualifiedRunner.capabilities(self)

    def execute(self, operation, token):
        if operation.name != "executor_verify":
            raise AssertionError("schema capture must not execute a command")
        # Expected deterministic verifier path after fake model final.
        return ToolResult.success(
            {
                "exit_code": 0,
                "stdout": "synthetic-only verifier",
                "stderr": "",
                "publication": "none",
            },
            meta={"execution_started": True},
        )


@pytest.mark.parametrize("cap", [40000, 12000])
def test_connected_actual_wire_budget(tmp_path, monkeypatch, cap):
    async def run():
        wires = []
        raw_wires = []

        async def completion(request):
            raw = await request.read()
            body = json.loads(raw)
            wires.append(body)
            raw_wires.append(raw)
            # No real model; return terminal synthetic text only.
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {"content": "Synthetic measurement only."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 20, "total_tokens": 220},
                }
            )

        provider = web.Application()
        provider.router.add_post("/v1/chat/completions", completion)
        async with TestServer(provider) as endpoint:
            config = ModelConfig(
                "local",
                "qwen3:8b",
                base_url=str(endpoint.make_url("/v1/chat/completions")),
                max_tokens=1024,
                context_limit_tokens=8192,
                context_limit_source="verified_capability",
                input_budget_chars=cap,
                thinking_enabled=False,
                reasoning_effort="instant",
            )
            monkeypatch.setattr("server.http.app.load_model_configs", lambda: config)
            root = tmp_path / "executor-project"
            root.mkdir(mode=0o700)
            (root / "source.txt").write_text("Entirely synthetic source")
            makefile = b".PHONY: check\ncheck:\n\tpython3 -m unittest discover -v\n"
            (root / "Makefile").write_bytes(makefile)
            private = Ed25519PrivateKey.generate()
            binding = ExecutorBinding("local_unauth", "work", "home", "gen", 1, "root")
            device = DeviceExecutor.create(
                tmp_path / "device.db",
                private,
                binding,
                root,
                processes=CapabilityOnlyRunner(root, binding.principal_id),
            )
            router = ConnectedExecutorRouter(
                (binding,),
                (
                    DeviceRegistration(
                        "home",
                        "gen",
                        device.ledger_id,
                        private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex(),
                    ),
                ),
                tmp_path / "server.db",
                initialize=True,
                verifier_criteria={binding.digest: hashlib.sha256(makefile).hexdigest()},
            )
            store = TaskRunStore(tmp_path / "runs.db")
            app = create_app(
                connected_executor=router,
                ui_storage=InMemoryUISessionStorage(),
                task_run_store=store,
                auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
            )
            async with TestClient(TestServer(app)) as client:
                task = asyncio.create_task(
                    device.connect_once(
                        str(client.make_url("/executor/v1/connect")),
                        allow_insecure_loopback=True,
                    )
                )
                try:
                    for _ in range(100):
                        if router.available(binding):
                            break
                        await asyncio.sleep(0.01)
                    assert router.available(binding)
                    created = await (
                        await client.post("/ui/api/connected/projects/work/sessions")
                    ).json()
                    sid = created["session"]["session_id"]
                    response = await client.post(
                        "/ui/api/chat/send",
                        headers={"X-Slavik-Session": sid},
                        json={"content": GOAL},
                    )
                    body = await response.text()
                    results = {
                        "cap": cap,
                        "provider_requests": len(wires),
                        "http_status": response.status,
                        "device_advertised": sorted(device.capabilities()),
                        "goal_chars": len(GOAL),
                        "synthetic_provider_and_process": True,
                        "response_suffix": body[-1200:],
                    }
                    if wires:
                        first = wires[0]
                        report = measure_provider_payload(first, budget_chars=cap)
                        results.update(
                            {
                                "first_payload_chars": report.payload_chars,
                                "actual_wire_bytes": len(raw_wires[0]),
                                "actual_wire_sha256": hashlib.sha256(raw_wires[0]).hexdigest(),
                                "decoded_json_chars": len(json.dumps(first, ensure_ascii=False)),
                                "decoded_json_utf8_bytes": len(
                                    json.dumps(first, ensure_ascii=False).encode()
                                ),
                                "messages_chars": report.messages_chars,
                                "tools_chars": report.tool_schemas_chars,
                                "provider_fields_chars": report.provider_fields_chars,
                                "output_tokens": report.output_reserve_tokens,
                                "over_budget": report.over_budget,
                                "role_content_chars": [
                                    {"role": m.get("role"), "chars": len(str(m.get("content")))}
                                    for m in first.get("messages", [])
                                ],
                                "tools": [
                                    {
                                        "name": t["function"]["name"],
                                        "schema_chars": len(
                                            json.dumps(t, ensure_ascii=False, separators=(",", ":"))
                                        ),
                                    }
                                    for t in first.get("tools", [])
                                ],
                                "goal_preserved": any(
                                    GOAL in str(m.get("content")) for m in first["messages"]
                                ),
                                "wire_reasoning_effort": first.get("reasoning_effort"),
                                "body_sha256": hashlib.sha256(
                                    json.dumps(first, ensure_ascii=False, sort_keys=True).encode()
                                ).hexdigest(),
                            }
                        )
                    if cap == 12000:
                        assert not wires, "oversize body reached transport"
                        assert (
                            "generation_transform_failed" in body
                            or "model_input_budget_exhausted" in body
                        )
                    else:
                        assert len(wires) == 1
                        assert len(raw_wires[0]) <= cap
                        assert results["goal_preserved"]
                        assert len(first["tools"]) == 9
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())

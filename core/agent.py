from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, cast

from config.computer_backend_config import resolve_computer_backend_config
from config.memory_config import MemoryConfig, load_memory_config
from config.shell_config import DEFAULT_SHELL_CONFIG_PATH
from config.tools_config import ToolsConfig, load_tools_config, save_tools_config
from core.agent_computer import AgentComputerRuntime
from core.agent_memory import AgentMemoryMixin
from core.agent_routing import AgentRoutingMixin
from core.agent_tools import AgentToolsMixin, PendingChatApproval, credential_fingerprint
from core.approval_policy import ApprovalCategory, ApprovalRequest
from core.auto_preset import AutoPresetRunner
from core.browser_service import BrowserProfile
from core.computer_activity_log import ComputerActivityLog
from core.computer_backend import (
    ComputerBackend,
    LocalComputerBackend,
    python_execution_reading,
)
from core.connected_dispatch import ConnectedGatewayDispatch
from core.container_computer_backend import ContainerComputerBackend
from core.decision.handler import DecisionHandler
from core.decision.models import DecisionPacket
from core.desktop_policy import DesktopPolicyRuntime, DesktopPolicyStore
from core.desktop_runtime import DesktopExecutionControl, DesktopRunCoordinator, DesktopRuntime
from core.desktop_security import DesktopPathSecurity
from core.managed_workspace import ManagedWorkspacePool, WorkspaceAccess
from core.plan_compiler import compile_structured_plan_steps
from core.response_preferences import ResponsePreferences
from core.rootless_podman import QUALIFIED_PYTHON_IMAGE
from core.rule_engine import RuleEngine
from core.skills.candidates import SkillCandidateWriter
from core.skills.index import SkillIndex, SkillMatch
from core.tracer import Tracer
from core.user_auth import UserAuthRequest
from core.workspace_process_registry import WorkspaceProcessRegistry
from core.workspace_process_service import WorkspaceProcessService
from core.workspace_python_execution import RootlessPythonExecutor
from llm.brain_base import Brain
from llm.brain_factory import create_brain
from llm.brain_manager import BrainManager
from llm.capabilities import NativeToolQualification
from llm.chatgpt_plan import ChatGPTPlan
from llm.types import ModelConfig
from memory.atom_embedding_index import AtomEmbeddingIndex
from memory.canonical_aggregator import CanonicalAggregator
from memory.canonical_atom_store import CanonicalAtomStore
from memory.categorized_memory_store import CategorizedMemoryStore
from memory.claim_extractor import ClaimExtractor, ExtractorConfig
from memory.memory_companion_store import MemoryCompanionStore
from memory.memory_inbox_writer import MemoryInboxWriter
from memory.memory_manager import MemoryManager
from memory.memory_retrieval import (
    RetrievalConfig,
)
from memory.session_summarizer import SessionSummarizer
from memory.vector_index import VectorIndex
from shared.models import (
    JSONValue,
    LLMMessage,
    TaskPlan,
    ToolCallRecord,
    ToolResult,
    WorkspaceDiffEntry,
)
from shared.sandbox import CHATGPT_PLAN_STORAGE
from shared.tool_availability import ToolAvailability
from tools.capability_lookup_tool import CapabilityLookupTool
from tools.desktop_browser_tool import DesktopBrowserTool
from tools.desktop_gui_tool import DesktopGuiTool
from tools.desktop_system_tools import (
    DesktopClipboardTool,
    DesktopPackageTool,
    DesktopProcessTool,
    DesktopSessionTool,
    DesktopSystemdTool,
    DesktopSystemInfoTool,
    DesktopUnverifiedLaunchCleanupTool,
)
from tools.desktop_tools import (
    DesktopArchiveExtractTool,
    DesktopFileDeleteTool,
    DesktopFileReadTool,
    DesktopFileSearchTool,
    DesktopFileTransferTool,
    DesktopFileWriteTool,
    DesktopLaunchTool,
    DesktopOpenTool,
    DesktopShellTool,
    DesktopVerifyTool,
)
from tools.filesystem_tool import SANDBOX_ROOT, FilesystemTool
from tools.http_client import HttpClient, HttpConfig
from tools.image_analyze_tool import ImageAnalyzeTool
from tools.image_generate_tool import ImageGenerateTool
from tools.project_tool import ProjectTool
from tools.protocols import Tool
from tools.shell_tool import ShellTool
from tools.stt_tool import SttTool
from tools.tool_descriptors import get_tool_metadata
from tools.tool_registry import ToolCapability, ToolHandler, ToolRegistry
from tools.tts_tool import TtsTool
from tools.web_search_tool import WebSearchTool
from tools.workspace_process_tools import (
    WorkspaceProcessKillTool,
    WorkspaceProcessLogTool,
    WorkspaceProcessPollTool,
)
from tools.workspace_tools import (
    MAX_FILE_BYTES,  # noqa: F401 — re-export для core.agent_tools._max_file_bytes
    WORKSPACE_ROOT,
    ApplyPatchTool,
    CreateFileTool,
    DeleteFileTool,
    ListFilesTool,
    MoveFileTool,
    ReadFileTool,
    RenameFileTool,
    RunCodeTool,
    SearchFilesTool,
    WorkspaceTerminalRunTool,
    WriteFileTool,
)

DEFAULT_TOOLS = {
    "fs": True,
    "shell": False,
    "web": False,
    "project": True,
    "image_analyze": False,
    "image_generate": False,
    "tts": False,
    "stt": False,
    "workspace_run": True,
    "safe_mode": True,
}
SAFE_MODE_TOOLS_OFF = {
    "web",
    "web_search",
    "shell",
    "project",
    "tts",
    "stt",
    "http_client",
    "image_analyze",
    "image_generate",
    "workspace_run",
    "workspace_terminal_run",
    "workspace_poll",
    "workspace_log",
    "workspace_kill",
}
SKILL_CANDIDATE_TOOL_ERROR_THRESHOLD = 3
CHAT_EXPOSED_READ_TOOLS: Final[frozenset[str]] = frozenset(
    {"web", "workspace_list", "workspace_read", "workspace_search", "capability_lookup"}
)


@dataclass(frozen=True)
class _WorkspaceRunObservation:
    """One reading of the run backend: health plus the stage of the principal."""

    availability: ToolAvailability
    stage_blocked: bool


class Agent(AgentRoutingMixin, AgentToolsMixin, AgentMemoryMixin):
    """SlavikAI Core v1.0 — Распределённый рассуждающий агент."""

    def _tool_key_handle(self, provider: str, purpose: str) -> Callable[[], str | None] | None:
        factory = getattr(self, "_tool_key_handle_factory", None)
        return factory(provider, purpose) if factory is not None else None

    def compile_plan_steps(
        self,
        goal: str,
        audit_log: list[dict[str, JSONValue]],
    ) -> list[dict[str, JSONValue]]:
        return compile_structured_plan_steps(
            brain=self._get_main_brain(),
            config=self.main_config,
            goal=goal,
            audit_log=audit_log,
            available_tools=self.tool_registry.list_tool_specs(),
            tracer=getattr(self, "tracer", None),
        )

    def __init__(
        self,
        brain: Brain | None = None,
        enable_tools: dict[str, bool] | None = None,
        main_config: ModelConfig | None = None,
        main_api_key: str | None = None,
        main_api_key_provider: Callable[[], str | None] | None = None,
        brain_manager: BrainManager | None = None,
        user_id: str = "local",
        memory_db_path: str | None = None,
        vectors_db_path: str | None = None,
        memory_companion_db_path: str | None = None,
        memory_inbox_db_path: str | None = None,
        canonical_atoms_db_path: str | None = None,
        embeddings_provider: Literal["local", "openai"] = "local",
        embeddings_local_model: str = "all-MiniLM-L6-v2",
        embeddings_openai_model: str = "text-embedding-3-small",
        embeddings_openai_api_key: str | None = None,
        embeddings_openai_api_key_provider: Callable[[], str | None] | None = None,
        desktop_policy_store: DesktopPolicyStore | None = None,
        desktop_home: Path | None = None,
        desktop_run_coordinator: DesktopRunCoordinator | None = None,
        workspace_executor: RootlessPythonExecutor | None = None,
        workspace_access: WorkspaceAccess | None = None,
        workspace_pool: ManagedWorkspacePool | None = None,
        process_registry: WorkspaceProcessRegistry | None = None,
        run_stop_store: object | None = None,
        connected_dispatch: ConnectedGatewayDispatch | None = None,
        chatgpt_plan: ChatGPTPlan | None = None,
        fallback_workspace_root: Path | str | None = None,
        fallback_sandbox_root: Path | str | None = None,
        tool_key_handle_factory: Callable[[str, str], Callable[[], str | None]] | None = None,
    ) -> None:
        if connected_dispatch is not None and any(
            value is not None
            for value in (
                workspace_access,
                workspace_executor,
                workspace_pool,
                process_registry,
                fallback_workspace_root,
                fallback_sandbox_root,
            )
        ):
            raise ValueError("Connected executor cannot be composed with a backend-local workspace")
        self._connected_dispatch = connected_dispatch
        if workspace_access is not None and workspace_access.principal_id != user_id:
            raise ValueError("workspace principal mismatch")
        if workspace_executor is not None and (
            workspace_access is None
            or workspace_access.workspace is not workspace_executor.workspace
            or workspace_access.environment_revision != workspace_executor.environment_revision
            or workspace_pool is None
            or workspace_pool.execution_state_root != workspace_executor.profile.state_root
            or not workspace_pool.owns(user_id, workspace_access.workspace)
        ):
            raise ValueError("workspace execution binding mismatch")
        self._workspace_executor = workspace_executor
        # E04-T04: remembered only to tell a degraded environment from one that
        # was never qualified.
        self._workspace_run_was_available = False
        # The last listing reading; a reason is built only from its own pass.
        self._workspace_run_observation: _WorkspaceRunObservation | None = None
        self._workspace_access = workspace_access
        self._workspace_pool = workspace_pool
        self._workspace_process_registry = process_registry
        self._workspace_process_service = (
            WorkspaceProcessService(process_registry) if process_registry is not None else None
        )
        # Durable STOP store supplied by the server composition root through
        # the same seam as TaskRunStore (no module-level singleton).
        self._run_stop_store: object | None = run_stop_store
        # Per-principal fallback sandbox root bound by the server
        # factory (owner: legacy sandbox/project; member: its
        # principals root; managed pool: the managed root). None
        # keeps legacy shared-root behaviour for direct/local use.
        self.fallback_workspace_root: Path | None = (
            Path(fallback_workspace_root).expanduser().resolve()
            if fallback_workspace_root is not None
            else None
        )
        # Sandbox area for fs/image tools: owner sandbox/, member
        # sandbox-principals/<hash>/ (outside the owner's area, and
        # holding no sibling member), managed pool the managed root
        # itself (its parent holds other principals' workspaces).
        self.fallback_sandbox_root: Path | None = (
            Path(fallback_sandbox_root).expanduser().resolve()
            if fallback_sandbox_root is not None
            else self.fallback_workspace_root.parent
            if self.fallback_workspace_root is not None
            else None
        )
        self._chatgpt_plan = chatgpt_plan
        self._python_backend: ComputerBackend | None = (
            ContainerComputerBackend(
                image=QUALIFIED_PYTHON_IMAGE,
                project_root=workspace_executor.workspace.root,
                runtime="podman",
                python_executor=workspace_executor,
            )
            if workspace_executor is not None
            else None
        )
        self.main_config = main_config
        # Bounded handle: raw key is not retained.
        self.main_api_key = None if main_api_key_provider is not None else main_api_key
        self._main_api_key_provider = main_api_key_provider
        self._main_api_key_fingerprint = credential_fingerprint(
            main_api_key_provider() if main_api_key_provider is not None else main_api_key
        )
        self._native_tool_qualification: NativeToolQualification | None = None
        self.shell_config_path = str(DEFAULT_SHELL_CONFIG_PATH)
        self._external_brain = brain
        self._brain_manager = brain_manager
        self.user_id = user_id
        self.memory_config: MemoryConfig = load_memory_config()
        self._interaction_store = (
            MemoryCompanionStore(memory_companion_db_path)
            if memory_companion_db_path
            else MemoryCompanionStore()
        )
        self._rule_engine = RuleEngine()
        self.last_chat_interaction_id: str | None = None

        self.brain = self._build_brain()
        self.logger = logging.getLogger("SlavikAI.Agent")
        # One scoped Agent serves one principal/session: the instance
        # stamp separates parallel chats of the same principal in the
        # shared trace/tool-call logs (exact binding for file merge).
        self.trace_instance_id = uuid.uuid4().hex
        self.tracer = Tracer(principal_id=user_id, instance_id=self.trace_instance_id)
        self.auto_preset = AutoPresetRunner(
            self,
            workspace_root=self.fallback_workspace_root,
            progress_callback=self._record_auto_progress,
        )
        self.desktop_execution_control = DesktopExecutionControl()
        self.desktop_runtime = DesktopRuntime(
            self,
            run_coordinator=desktop_run_coordinator,
        )
        self.tools_enabled = enable_tools or self._load_tools()
        self.desktop_policy_store = desktop_policy_store or DesktopPolicyStore()
        project_root = Path(__file__).resolve().parents[1]
        self.desktop_security = DesktopPathSecurity(
            home=desktop_home,
            policy_store_path=self.desktop_policy_store.path,
            protected_paths=(
                *(workspace_pool.protected_roots if workspace_pool is not None else ()),
                project_root / "config",
                CHATGPT_PLAN_STORAGE,
                project_root / "core" / "approval_policy.py",
                project_root / "core" / "agent.py",
                project_root / "core" / "desktop_policy.py",
                project_root / "core" / "desktop_runtime.py",
                project_root / "core" / "desktop_security.py",
                project_root / "core" / "tool_gateway.py",
                project_root / "core" / "tool_loop.py",
                project_root / "core" / "rootless_stage_helper.py",
                project_root / "core" / "rootless_staging.py",
                project_root / "core" / "rootless_podman.py",
                project_root / "core" / "managed_workspace.py",
                project_root / "core" / "workspace_python_execution.py",
                project_root / "core" / "task_run_storage.py",
                project_root / "shared" / "tool_capture.py",
                project_root / "requirements.in",
                project_root / "requirements.txt",
                project_root / "constraints.txt",
                project_root / "tools" / "desktop_tools.py",
                project_root / "tools" / "desktop_browser_tool.py",
                project_root / "tools" / "desktop_gui_tool.py",
                project_root / "tools" / "desktop_system_tools.py",
                project_root / "tools" / "tool_descriptors.py",
                project_root / "tools" / "tool_registry.py",
                project_root / "server" / "http" / "handlers" / "decision.py",
                project_root / "server" / "http" / "handlers" / "desktop.py",
            ),
        )
        try:
            persistent_desktop_rules = self.desktop_policy_store.list_rules()
        except (OSError, ValueError) as exc:
            persistent_desktop_rules = []
            load_errors = self.desktop_policy_store.list_load_errors()
            self.logger.error(
                "Desktop approval store rejected; persistent approvals disabled fail-closed",
                extra={
                    "path": str(self.desktop_policy_store.path),
                    "errors": load_errors or [str(exc)],
                },
            )
            self.tracer.log(
                "desktop_policy_store_invalid",
                "Persistent Desktop approvals disabled fail-closed",
                {
                    "path": str(self.desktop_policy_store.path),
                    "errors": load_errors or [str(exc)],
                },
            )
        self.desktop_policy_runtime = DesktopPolicyRuntime(persistent_desktop_rules)
        self.tool_registry = ToolRegistry(
            safe_block=SAFE_MODE_TOOLS_OFF,
            principal_id=user_id,
            instance_id=self.trace_instance_id,
        )
        # ADR-0007: agent-internal tools that spend provider keys
        # (TTS/STT/image/web-search/project embeddings) receive bounded
        # credential handles from the scoped factory, keyed by
        # (provider, purpose); they never resolve owner keys
        # themselves. None keeps direct/local owner construction.
        self._tool_key_handle_factory = tool_key_handle_factory
        self.web_tool = WebSearchTool(
            api_key_provider_factory=(
                (lambda provider: tool_key_handle_factory(provider, "web_search"))
                if tool_key_handle_factory is not None
                else None
            )
        )
        self._register_tools()
        if self.tools_enabled.get("safe_mode", False):
            self._apply_safe_mode(True)
        self.memory = MemoryManager(memory_db_path or "memory/memory.db")
        self._memory_inbox_store = (
            CategorizedMemoryStore(memory_inbox_db_path)
            if memory_inbox_db_path
            else CategorizedMemoryStore()
        )
        self._memory_inbox_writer = MemoryInboxWriter(self._memory_inbox_store, self.memory_config)
        self._vectors_db_path = vectors_db_path or "memory/vectors.db"
        self.vectors = VectorIndex(
            self._vectors_db_path,
            provider=embeddings_provider,
            local_model=embeddings_local_model,
            openai_model=embeddings_openai_model,
            openai_api_key=embeddings_openai_api_key_provider or embeddings_openai_api_key,
        )
        self._canonical_store = (
            CanonicalAtomStore(canonical_atoms_db_path)
            if canonical_atoms_db_path
            else CanonicalAtomStore()
        )
        self._claim_extractor = ClaimExtractor(
            config=ExtractorConfig(enable_llm_enrichment=True),
            brain=self.brain,
        )
        self._canonical_aggregator = CanonicalAggregator(self._canonical_store)
        self._atom_embedding_index = AtomEmbeddingIndex(self.vectors, self._canonical_store)
        self._session_summarizer = SessionSummarizer(self.brain)
        self._retrieval_config = RetrievalConfig()
        self.skill_index = SkillIndex.load_default()
        self._skill_candidate_writer = SkillCandidateWriter()
        self.response_preferences = ResponsePreferences()
        self.short_term: list[LLMMessage] = []
        self.conversation_id = str(uuid.uuid4())
        self.session_id: str | None = (
            workspace_access.session_id if workspace_access is not None else None
        )
        self.approved_categories: set[ApprovalCategory] = set()
        self.runtime_mode = "ask"
        self.runtime_active_plan: dict[str, JSONValue] | None = None
        self.runtime_active_task: dict[str, JSONValue] | None = None
        self.runtime_auto_state: dict[str, JSONValue] | None = None
        self.runtime_plan_guard_enabled = False
        self.runtime_workspace_root: str | None = (
            str(workspace_access.workspace.root) if workspace_access is not None else None
        )
        self.last_plan: TaskPlan | None = None
        self.last_plan_original: TaskPlan | None = None
        self.last_hints_used: list[str] = []
        self.last_hints_meta: list[dict[str, str]] = []
        self.last_context_text: str | None = None
        self._last_skill_match: SkillMatch | None = None
        self._last_user_input: str | None = None
        self._tool_error_counts: dict[str, int] = {}
        self._skill_metrics: dict[str, int] = {
            "skill_match_hit": 0,
            "skill_match_miss": 0,
            "ambiguous_count": 0,
            "deprecated_count": 0,
            "verifier_fail_count": 0,
            "candidate_written_count": 0,
        }
        self.decision_handler = DecisionHandler()
        self._pending_chat_approval: PendingChatApproval | None = None
        self._active_desktop_run_id: str | None = None
        self.last_approval_request: ApprovalRequest | None = None
        self.last_user_auth_request: UserAuthRequest | None = None
        self.last_approval_source_endpoint: str | None = None
        self.last_approval_resume_payload: dict[str, JSONValue] | None = None
        self.last_decision_packet: DecisionPacket | None = None
        self.last_reasoning: str | None = None
        self.last_stream_response_raw: str | None = None
        self.last_plan_summary: str | None = None
        self.last_execution_summary: str | None = None
        self.last_auto_state: dict[str, JSONValue] | None = None
        self._auto_progress_events: list[dict[str, JSONValue]] = []
        self._auto_progress_lock = threading.Lock()
        self.workspace_file_path: str | None = None
        self.workspace_file_content: str | None = None
        self.workspace_selection: str | None = None
        self._workspace_diff_baselines: dict[str, str] = {}
        self._workspace_diffs: dict[str, WorkspaceDiffEntry] = {}
        self._computer_log = ComputerActivityLog()
        self._generation_run_sink: object | None = None

    def attach_generation_run_sink(self, sink: object) -> None:
        """Route this run's desktop identity into the caller's binding.

        #362 review P1: the server owns one binding per chat
        generation; the run writes its identity there at the moment
        the identity is minted, so a later cancel reads that saved
        value instead of this Agent's mutable field.
        """
        self._generation_run_sink = sink

    def detach_generation_run_sink(self) -> None:
        self._generation_run_sink = None

    def _bind_generation_run(self, run_id: str | None) -> None:
        bind = getattr(self._generation_run_sink, "bind", None)
        if callable(bind):
            bind(run_id)

    @property
    def active_desktop_run_id(self) -> str | None:
        """Identity of the desktop run this Agent is executing, if any.

        Read-only trusted server context (#358 seam item 4): the same
        identity the ToolGateway approval context and the approval
        pause/resume carry, so a server-side STOP targets the run's
        own host processes rather than a model-supplied id. ``None``
        when the current run did not open a desktop run.
        """
        return self._active_desktop_run_id

    def _review_answer(self, answer: str) -> str:
        return answer

    def _record_auto_progress(self, state: dict[str, JSONValue]) -> None:
        with self._auto_progress_lock:
            self._auto_progress_events.append(dict(state))

    def drain_auto_progress_events(self) -> list[dict[str, JSONValue]]:
        with self._auto_progress_lock:
            events = [dict(item) for item in self._auto_progress_events]
            self._auto_progress_events.clear()
            return events

    def make_computer_runtime(self) -> AgentComputerRuntime:
        cfg = resolve_computer_backend_config()
        backend: ComputerBackend
        executor = self._workspace_executor
        if executor is not None:
            backend = ContainerComputerBackend(
                image=QUALIFIED_PYTHON_IMAGE,
                project_root=Path(self.runtime_workspace_root)
                if self.runtime_workspace_root
                else executor.workspace.root,
                runtime="podman",
                python_executor=executor,
                file_gateway=self._build_tool_gateway(),
            )
        elif cfg.mode == "container":
            backend = ContainerComputerBackend(
                image=cfg.container_image,
                project_root=(
                    Path(runtime_root)
                    if (runtime_root := getattr(self, "runtime_workspace_root", None))
                    else getattr(self, "fallback_workspace_root", None) or WORKSPACE_ROOT
                ),
                container_workspace=cfg.container_workspace,
                runtime=cfg.container_engine,
            )
        else:
            backend = LocalComputerBackend(gateway=self._build_tool_gateway())
        return AgentComputerRuntime(backend=backend)

    def _build_brain(self) -> Brain:
        if self._brain_manager:
            return self._brain_manager.build()
        if self._external_brain:
            return self._external_brain
        if self.main_config is None:
            raise RuntimeError("Не выбрана модель. Укажите model id в настройках.")
        main_brain = create_brain(
            self.main_config,
            api_key=self.main_api_key,
            api_key_provider=self._main_api_key_provider,
            qualification=self._native_tool_qualification,
            chatgpt_plan=self._chatgpt_plan,
            principal=self.user_id,
        )
        return main_brain

    def set_native_tool_qualification(self, proof: NativeToolQualification | None) -> None:
        if self._external_brain is not None or self._brain_manager is not None:
            raise RuntimeError("Qualification requires the configured session model")
        self._native_tool_qualification = proof
        self.brain = self._build_brain()

    def _workspace_run_availability(self) -> ToolAvailability:
        """Health of the backend that would run the model's script (E04-T04).

        Evaluated on every listing: no TTL cache, so a backend that loses or
        regains its qualified profile changes the published list at the next
        run start instead of serving a stale claim.

        The stage question is asked here, next to the probe, and both answers
        travel together: the reason for hiding the tool is built from this one
        reading, never from a later second look at the same state (DOT on #338).
        """
        observation = self._observe_workspace_run()
        self._workspace_run_observation = observation
        if observation.availability is ToolAvailability.AVAILABLE:
            self._workspace_run_was_available = True
        return observation.availability

    def _observe_workspace_run(self) -> _WorkspaceRunObservation:
        """The probe and the stage question, read once for one listing pass.

        The backend answers both in one reading (``python_execution_reading``);
        asking the pool again here would be a second look at a state that may
        have changed (DOT P2 on #342).
        """
        reading = python_execution_reading(self._python_backend, principal_id=self.user_id)
        return _WorkspaceRunObservation(
            availability=reading.availability,
            stage_blocked=reading.principal_stage_busy,
        )

    def _workspace_process_availability(self) -> ToolAvailability:
        """Health of the registry backend that would run process tools."""
        service = self._workspace_process_service
        if service is None:
            return ToolAvailability.UNAVAILABLE
        try:
            return (
                ToolAvailability.AVAILABLE
                if service.is_available()
                else ToolAvailability.UNAVAILABLE
            )
        except Exception:  # noqa: BLE001 - a failed probe proves nothing
            return ToolAvailability.UNKNOWN

    def _workspace_run_hidden_detail(
        self, availability: ToolAvailability
    ) -> tuple[str, str, bool] | None:
        """Why ``workspace_run`` is hidden: (reason_code, message, review).

        Called with the probe result that hid the tool, so the answer is that
        result and never a second probe (DOT P2 on #338). A blocked principal
        is not a broken environment: the retained stage of the same principal
        refuses ``prepare`` while the profile and the helper are healthy, so it
        keeps its own reason and asks for review of the earlier run.
        """
        if self._python_backend is None:
            return (
                "sandbox_execution_unavailable",
                "Изолированное исполнение не выдано этому агенту: квалифицированный backend "
                "отсутствует. Нужна проверка конфигурации rootless-среды.",
                False,
            )
        observation = self._workspace_run_observation
        if observation is not None and observation.availability is availability:
            if observation.stage_blocked:
                return (
                    "workspace_principal_stage_busy",
                    "У principal есть активный или удержанный stage: следующий запуск "
                    "заблокирован до проверки предыдущего исполнения.",
                    True,
                )
        if availability is ToolAvailability.AVAILABLE:
            return None
        if availability is ToolAvailability.UNAVAILABLE:
            if self._workspace_run_was_available:
                return (
                    "sandbox_execution_unavailable",
                    "Среда изолированного исполнения деградировала после начала работы: проба "
                    "перестала подтверждать запуск. Автоматическое восстановление не "
                    "выполняется, нужна проверка среды.",
                    False,
                )
            return (
                "sandbox_execution_unavailable",
                "Среда изолированного исполнения недоступна: проба не подтвердила запуск. "
                "Нужна проверка среды.",
                False,
            )
        return (
            "sandbox_execution_unverified",
            "Среда изолированного исполнения не подтверждена: проба не дала доступного "
            "ответа. Запуск не выполнялся; нужна проверка квалификации окружения.",
            False,
        )

    def _register_tools(self) -> None:
        def register_tool(
            name: str,
            handler: Tool | ToolHandler,
            *,
            enabled: bool,
            capability: ToolCapability | None = None,
            risk_classes: list[str] | None = None,
            execution_targets: set[str] | None = None,
            model_exposed: bool = True,
            availability: Callable[[], ToolAvailability] | None = None,
            unavailable_detail: (
                Callable[[ToolAvailability], tuple[str, str, bool] | None] | None
            ) = None,
        ) -> None:
            metadata = get_tool_metadata(name)
            connected = self._connected_dispatch
            if connected is not None and name == "workspace_terminal_run":
                model_exposed = True
            if connected is not None and not connected.allows_local(name):

                def connected_availability() -> ToolAvailability:
                    return (
                        ToolAvailability.AVAILABLE
                        if connected.supports(name)
                        else ToolAvailability.UNAVAILABLE
                    )

                availability = connected_availability
                unavailable_detail = None
            # No explicit capability: the tool spec is the authority
            # (E05-T03). A tool with no declared capability anywhere
            # fails fast at startup instead of registering unclassified.
            resolved_capability = capability if capability is not None else metadata.capability
            if resolved_capability is None:
                raise ValueError(f"tool {name} has no declared capability")
            self.tool_registry.register(
                name,
                handler,
                enabled=enabled,
                capability=resolved_capability,
                risk_classes=risk_classes,
                description=metadata.description,
                parameters_schema=metadata.parameters_schema,
                chat_exposed=name in CHAT_EXPOSED_READ_TOOLS,
                execution_targets=execution_targets,
                model_exposed=model_exposed,
                availability=availability,
                unavailable_detail=unavailable_detail,
            )

        # Registered but never model-exposed. Only ToolGateway.verify_connected
        # obtains the internal canonical-verifier authority for an admitted Auto run.
        self.tool_registry.register(
            "executor_verify",
            lambda _request: ToolResult.failure("Connected verifier requires trusted gateway"),
            enabled=True,
            capability="exec",
            risk_classes=["execute"],
            description="Server-only canonical verification on the pinned executor.",
            parameters_schema={
                "type": "object",
                "properties": {"criterion_sha256": {"type": "string"}},
                "required": ["criterion_sha256"],
                "additionalProperties": False,
            },
            model_exposed=False,
            confirmed_decision_only=True,
            execution_targets={"sandbox"},
            availability=lambda: ToolAvailability.AVAILABLE
            if self._connected_dispatch is not None
            and self._connected_dispatch.supports("executor_verify")
            else ToolAvailability.UNAVAILABLE,
        )
        register_tool("capability_lookup", CapabilityLookupTool(), enabled=True, capability="read")
        register_tool(
            "fs",
            FilesystemTool(sandbox_root_getter=lambda: self.fallback_sandbox_root),
            enabled=self.tools_enabled.get("fs", False),
            capability="exec",
        )
        register_tool(
            "web",
            self.web_tool.handle,
            enabled=self.tools_enabled.get("web", False),
            capability="read",
            risk_classes=["read", "network", "external_side_effect"],
        )
        register_tool(
            "shell",
            ShellTool(),
            enabled=self.tools_enabled.get("shell", False),
            capability="exec",
            risk_classes=["execute"],
        )
        register_tool(
            "project",
            ProjectTool(
                workspace_root_getter=lambda: (
                    Path(self.runtime_workspace_root)
                    if self.runtime_workspace_root
                    else self.fallback_workspace_root
                ),
                vectors_db_path_getter=lambda: getattr(self, "_vectors_db_path", None),
                embeddings_api_key_provider=self._tool_key_handle("openai", "embeddings"),
            ),
            enabled=self.tools_enabled.get("project", False),
            capability="exec",
            risk_classes=["execute"],
        )
        register_tool(
            "image_analyze",
            ImageAnalyzeTool(sandbox_root=self.fallback_sandbox_root or SANDBOX_ROOT),
            enabled=self.tools_enabled.get("image_analyze", False),
            capability="read",
        )
        register_tool(
            "image_generate",
            ImageGenerateTool(api_key_provider=self._tool_key_handle("xai", "image")),
            enabled=self.tools_enabled.get("image_generate", False),
            capability="exec",
            risk_classes=["execute", "network", "external_side_effect"],
        )
        http_client = HttpClient()
        tts_http_client = HttpClient(HttpConfig(max_bytes=20_000_000))
        register_tool(
            "tts",
            TtsTool(
                tts_http_client,
                api_key_provider=self._tool_key_handle("openai", "tts"),
                audio_root_getter=lambda: (
                    self.fallback_sandbox_root / "audio"
                    if self.fallback_sandbox_root is not None
                    else None
                ),
            ),
            enabled=self.tools_enabled.get("tts", False),
            capability="exec",
            risk_classes=["execute", "network", "external_side_effect"],
        )
        register_tool(
            "stt",
            SttTool(
                http_client,
                api_key_provider=self._tool_key_handle("openai", "stt"),
                audio_root_getter=lambda: (
                    self.fallback_sandbox_root / "audio"
                    if self.fallback_sandbox_root is not None
                    else None
                ),
            ),
            enabled=self.tools_enabled.get("stt", False),
            capability="exec",
            risk_classes=["execute", "network", "external_side_effect"],
        )
        register_tool(
            "workspace_list",
            ListFilesTool(),
            enabled=True,
            capability="read",
        )
        register_tool(
            "workspace_read",
            ReadFileTool(),
            enabled=True,
            capability="read",
        )
        register_tool(
            "workspace_write",
            WriteFileTool(),
            enabled=True,
            capability="write",
        )
        register_tool(
            "workspace_create",
            CreateFileTool(),
            enabled=True,
            capability="write",
        )
        register_tool(
            "workspace_rename",
            RenameFileTool(),
            enabled=True,
            capability="write",
        )
        register_tool(
            "workspace_move",
            MoveFileTool(),
            enabled=True,
            capability="write",
        )
        register_tool(
            "workspace_delete",
            DeleteFileTool(),
            enabled=True,
            capability="write",
            risk_classes=["write", "destructive"],
        )
        register_tool(
            "workspace_patch",
            ApplyPatchTool(),
            enabled=True,
            capability="write",
        )
        register_tool(
            "workspace_search",
            SearchFilesTool(),
            enabled=True,
            capability="read",
        )
        process_service = self._workspace_process_service
        register_tool(
            "workspace_run",
            RunCodeTool(
                backend=self._python_backend,
                principal_id=self.user_id,
                process_service=process_service,
            ),
            enabled=self.tools_enabled.get("workspace_run", True),
            capability="exec",
            risk_classes=["execute"],
            # E04-T04: the model sees this tool only while the qualified
            # backend proves it can run a script.
            availability=self._workspace_run_availability,
            unavailable_detail=self._workspace_run_hidden_detail,
        )
        register_tool(
            "workspace_terminal_run",
            WorkspaceTerminalRunTool(python_executor=self._workspace_executor),
            enabled=self.tools_enabled.get("workspace_run", True),
            capability="exec",
            risk_classes=["execute"],
            # A bounded, read-only diagnostic lane for qualified managed
            # workspaces; never advertised as a general model shell.
            model_exposed=False,
        )
        register_tool(
            "executor_artifact_observe",
            lambda _request: ToolResult.failure("Connected artifact requires trusted gateway"),
            enabled=self._connected_dispatch is not None,
            capability="read",
        )
        register_tool(
            "executor_artifact_run",
            lambda _request: ToolResult.failure("Connected artifact requires trusted gateway"),
            enabled=self._connected_dispatch is not None,
            capability="write",
            risk_classes=["destructive"],
        )
        register_tool(
            "workspace_git_stage",
            lambda _request: ToolResult.failure("Connected Git requires trusted gateway"),
            enabled=self._connected_dispatch is not None,
            capability="write",
            risk_classes=["destructive"],
        )
        register_tool(
            "workspace_git_commit",
            lambda _request: ToolResult.failure("Connected Git requires trusted gateway"),
            enabled=self._connected_dispatch is not None,
            capability="write",
            risk_classes=["destructive"],
        )
        register_tool(
            "workspace_poll",
            WorkspaceProcessPollTool(process_service),
            enabled=self.tools_enabled.get("workspace_run", True),
            capability="read",
            availability=self._workspace_process_availability,
        )
        register_tool(
            "workspace_log",
            WorkspaceProcessLogTool(process_service),
            enabled=self.tools_enabled.get("workspace_run", True),
            capability="read",
            availability=self._workspace_process_availability,
        )
        register_tool(
            "workspace_kill",
            WorkspaceProcessKillTool(process_service),
            enabled=self.tools_enabled.get("workspace_run", True),
            capability="exec",
            risk_classes=["execute"],
            availability=self._workspace_process_availability,
        )
        desktop_open = DesktopOpenTool(self.desktop_security)
        desktop_launcher = DesktopLaunchTool(
            self.desktop_security,
            cancelled=self.desktop_execution_control.cancelled,
            on_launch=self.desktop_execution_control.register_launch,
        )
        self.desktop_browser_tool = DesktopBrowserTool(
            self.desktop_security,
            cancelled=self.desktop_execution_control.cancelled,
            profile=BrowserProfile.default(owner_id=self.user_id),
        )
        self.desktop_gui_tool = DesktopGuiTool()
        desktop_process = DesktopProcessTool(
            self.desktop_security,
            launcher=desktop_launcher,
            cancelled=self.desktop_execution_control.cancelled,
        )
        desktop_tools: list[tuple[str, Tool, list[str]]] = [
            ("desktop_file_search", DesktopFileSearchTool(self.desktop_security), ["read"]),
            ("desktop_file_read", DesktopFileReadTool(self.desktop_security), ["read"]),
            ("desktop_file_write", DesktopFileWriteTool(self.desktop_security), ["write"]),
            (
                "desktop_file_transfer",
                DesktopFileTransferTool(self.desktop_security),
                ["write"],
            ),
            (
                "desktop_file_delete",
                DesktopFileDeleteTool(self.desktop_security),
                ["write", "destructive"],
            ),
            (
                "desktop_archive_extract",
                DesktopArchiveExtractTool(self.desktop_security),
                ["write"],
            ),
            (
                "desktop_shell",
                DesktopShellTool(
                    self.desktop_security,
                    cancelled=self.desktop_execution_control.cancelled,
                ),
                ["execute"],
            ),
            ("desktop_clipboard", DesktopClipboardTool(), ["external_side_effect"]),
            ("desktop_system_info", DesktopSystemInfoTool(), ["read"]),
            (
                "desktop_process",
                desktop_process,
                ["execute"],
            ),
            ("desktop_systemd", DesktopSystemdTool(), ["execute", "privileged"]),
            ("desktop_package", DesktopPackageTool(), ["install", "privileged"]),
            ("desktop_session", DesktopSessionTool(), ["external_side_effect"]),
            ("desktop_open", desktop_open, ["execute", "external_side_effect"]),
            (
                "desktop_browser",
                self.desktop_browser_tool,
                ["network", "external_side_effect"],
            ),
            (
                "desktop_gui",
                self.desktop_gui_tool,
                ["execute", "external_side_effect"],
            ),
            ("desktop_verify", DesktopVerifyTool(self.desktop_security), ["read"]),
        ]
        for name, handler, risk_classes in desktop_tools:
            register_tool(
                name,
                handler,
                enabled=True,
                risk_classes=risk_classes,
                execution_targets={"desktop"},
            )
        self.tool_registry.register(
            "desktop_cleanup_unverified_launches",
            DesktopUnverifiedLaunchCleanupTool(
                self.desktop_execution_control,
                desktop_process,
            ),
            enabled=True,
            capability="exec",
            risk_classes=["execute"],
            description="Rollback processes launched by the current failed Desktop run.",
            parameters_schema={"type": "object", "properties": {}, "additionalProperties": False},
            model_exposed=False,
            execution_targets={"desktop"},
        )
        self.tool_registry.register(
            "memory_save_confirmed",
            self._handle_confirmed_memory_save_tool,
            enabled=True,
            capability="write",
            risk_classes=["write"],
            description="Persist a server-validated Memory preview after explicit confirmation.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "proposed_action": {"type": "object"},
                    "source_kind": {"type": "string"},
                    "source_id": {"type": ["string", "null"]},
                },
                "required": ["proposed_action", "source_kind"],
                "additionalProperties": False,
            },
            model_exposed=False,
            confirmed_decision_only=True,
            execution_targets={"sandbox", "desktop"},
        )

    def close_desktop_resources(self) -> None:
        self.desktop_browser_tool.close()
        self.desktop_gui_tool.close()

    def close(self) -> None:
        # Closing is not a rejection: clear in-process approval state without
        # revoking the durable grant, so a restarted process can still resume.
        self._reset_approval_state(revoke_grant=False)
        self.desktop_runtime.close()
        self.memory.close()
        self.vectors.close()
        self._interaction_store.close()
        self._memory_inbox_store.close()
        self._canonical_store.close()

    def synthesize_speech(
        self,
        text: str,
        voice_id: str | None = None,
        fmt: str | None = None,
    ) -> ToolResult:
        args: dict[str, JSONValue] = {"text": text}
        if voice_id:
            args["voice_id"] = voice_id
        if fmt:
            args["format"] = fmt
        # User-initiated speak: explicit act context, chat default stays ask.
        return self.call_tool("tts", args=args, raw_input="api:tts", run_mode="act")

    def transcribe_audio(self, file_path: str, language: str | None = None) -> ToolResult:
        args: dict[str, JSONValue] = {"file_path": file_path}
        if language:
            args["language"] = language
        return self.call_tool("stt", args=args, raw_input="api:stt")

    def set_workspace_context(
        self,
        path: str | None,
        content: str | None,
        selection: str | None = None,
    ) -> None:
        """Сохраняет текущий контекст файла для LLM."""
        self.workspace_file_path = path
        self.workspace_file_content = content
        self.workspace_selection = selection

    def _load_tools(self) -> dict[str, bool]:
        try:
            return load_tools_config().to_dict()
        except Exception as exc:  # noqa: BLE001
            self.logger.warning(
                "Не удалось загрузить инструменты, используем значения по умолчанию: %s",
                exc,
            )
            return DEFAULT_TOOLS.copy()

    def get_available_tool_keys(self) -> list[str]:
        return [key for key in self.tools_enabled.keys() if key != "safe_mode"]

    def update_tools_enabled(self, state: dict[str, bool], *, persist: bool = True) -> None:
        self.tools_enabled.update(state)
        if persist:
            save_tools_config(ToolsConfig(**self.tools_enabled))
            self.tracer.log("tools_updated", "Инструменты обновлены", {"tools": self.tools_enabled})
        else:
            self.tracer.log(
                "tools_runtime_updated",
                "Runtime-инструменты обновлены",
                {"tools": self.tools_enabled},
            )
        for name, enabled in state.items():
            if name in self.tool_registry.list_tools():
                self.tool_registry.set_enabled(name, enabled)
        if state.get("safe_mode") is not None:
            self._apply_safe_mode(state["safe_mode"])

    def apply_runtime_tools_enabled(self, state: dict[str, bool]) -> None:
        self.update_tools_enabled(state, persist=False)

    def get_embeddings_model(self) -> str:
        return self.vectors.model_name

    def set_embeddings_model(self, model_name: str) -> None:
        normalized = model_name.strip()
        if not normalized:
            raise ValueError("embeddings model не должен быть пустым")
        self.set_embeddings_config(
            provider="local",
            local_model=normalized,
            openai_model=self.vectors.openai_model,
            openai_api_key=self.vectors.openai_api_key_source,
        )

    def set_embeddings_config(
        self,
        *,
        provider: Literal["local", "openai"],
        local_model: str,
        openai_model: str,
        openai_api_key: str | Callable[[], str | None] | None,
    ) -> None:
        normalized_provider = provider.strip().lower()
        normalized_local_model = local_model.strip()
        normalized_openai_model = openai_model.strip()
        if normalized_provider not in {"local", "openai"}:
            raise ValueError("embeddings provider должен быть local|openai")
        if not normalized_local_model:
            raise ValueError("local embeddings model не должен быть пустым")
        if not normalized_openai_model:
            raise ValueError("openai embeddings model не должен быть пустым")
        if (
            self.vectors.provider == normalized_provider
            and self.vectors.local_model == normalized_local_model
            and self.vectors.openai_model == normalized_openai_model
            and self.vectors.openai_api_key_source == openai_api_key
        ):
            return

        self.vectors.close()
        self.vectors = VectorIndex(
            self._vectors_db_path,
            provider=cast(Literal["local", "openai"], normalized_provider),
            local_model=normalized_local_model,
            openai_model=normalized_openai_model,
            openai_api_key=openai_api_key,
        )
        self._atom_embedding_index = AtomEmbeddingIndex(self.vectors, self._canonical_store)
        self.tracer.log(
            "embeddings_model_updated",
            "Embeddings model updated",
            {
                "provider": normalized_provider,
                "local_model": normalized_local_model,
                "openai_model": normalized_openai_model,
            },
        )

    def _apply_safe_mode(self, enabled: bool) -> None:
        self.tool_registry.apply_safe_mode(enabled)
        if enabled:
            self.tracer.log("safe_mode", "Safe mode enabled, unsafe tools disabled")
        else:
            self.tracer.log("safe_mode", "Safe mode disabled")

    def get_recent_tool_calls(self, limit: int = 50) -> list[ToolCallRecord]:
        return self.tool_registry.read_recent_calls(limit)

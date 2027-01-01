"""Selective runtime loading of the capability knowledge catalog (#693).

Intelligence-owned loader/search/selection over ``docs/agent/inventory.json``
and ``docs/agent/capabilities/*.md`` (47 thematic instructions). The catalog
is reference knowledge, never authority:

- selected documents are injected whole, bounded by an explicit char
  budget, at most ``max_docs`` per run; the full catalog is never loaded
  into a request;
- documentation does not grant tools, permissions, approvals or scope,
  and never overrides system policy, ToolGateway, STOP or verifier;
- live tool availability comes only from the caller's current snapshot
  (``available_tools``); a related tool absent from that snapshot is
  annotated as not published for this run, never invented;
- a document whose cited source fingerprints no longer match the tree
  is stale: it is excluded from injection and reported in diagnostics
  instead of being presented as current instruction;
- malformed inventory/documents fail closed: ``CapabilityCatalogError``
  and no partial injection. Callers log and continue with the
  pre-catalog behaviour; the catalog can only add bounded reference
  context, it cannot block or authorize an effect.

Search is deterministic lexical matching (no embeddings, no egress):
id/title/summary/read_when/related_tools plus Russian keyword aliases,
because the Owner's requests are usually Russian while the catalog
summaries are English. A matched skill boosts its mapped documents via
``skill_document_map``; skills keep their own validation and grants.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm.strict_json import loads_strict
from shared.models import JSONValue

CAPABILITY_CATALOG_VERSION = 1

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CATALOG_ROOT = _REPO_ROOT / "docs" / "agent"

MAX_INVENTORY_BYTES = 1_048_576
MAX_DOC_BYTES = 65_536
MAX_CAPABILITIES = 256
DEFAULT_MAX_DOCS = 3
DEFAULT_MAX_CHARS = 8_000
#: A known route char budget caps the catalog at a quarter of the input
#: budget so reference context cannot make the preserved set infeasible.
KNOWN_BUDGET_FRACTION_DIVISOR = 4

_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_TOKEN_RE = re.compile(r"[a-z0-9_]+|[а-яё]+", re.IGNORECASE)
_FRONTMATTER_ID_RE = re.compile(r"^id:\s*([a-z0-9][a-z0-9-]*)\s*$", re.MULTILINE)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "this",
        "that",
        "from",
        "into",
        "как",
        "что",
        "для",
        "или",
        "при",
        "это",
        "мне",
        "надо",
        "нужно",
        "пожалуйста",
        "сделай",
        "давай",
        "можно",
        "есть",
        "нет",
    }
)

#: Russian (and a few English) intent aliases per capability id. Search
#: data only; adding an alias never changes what a document may do.
_KEYWORD_ALIASES: dict[str, tuple[str, ...]] = {
    "android-client": ("андроид", "android", "телефон", "мобильн", "приложение на телефоне"),
    "browser-auth": ("авторизация", "логин", "вход", "access", "токен", "bearer", "сессия входа"),
    "chat-delivery": (
        "доставка сообщения",
        "не дошло",
        "дубль сообщения",
        "повторная отправка",
        "ack",
    ),
    "chat-organization": (
        "чаты",
        "список чатов",
        "экспорт чата",
        "импорт чата",
        "переименовать чат",
    ),
    "client-surfaces": ("интерфейс", "экран", "веб интерфейс", "поверхности"),
    "public-api": ("публичный api", "api для автоматизации", "slavik api"),
    "server-operations": (
        "сервер",
        "деплой",
        "deploy",
        "healthz",
        "перезапуск сервера",
        "бэкап",
        "backup",
    ),
    "session-history": ("история сессии", "история чата", "прошлая сессия", "восстановить диалог"),
    "user-settings": ("настройки", "settings", "предпочтения", "конфиг пользователя"),
    "approvals": ("подтверждение", "approval", "разрешение", "согласование", "одобрение", "грант"),
    "host-bridge-runtime": ("host bridge", "хост бридж", "демон", "broker"),
    "run-observability": ("статус run", "наблюдаемость", "лог run", "что происходит", "прогресс"),
    "run-stop-recovery": (
        "стоп",
        "stop",
        "остановить",
        "отмена",
        "завис",
        "восстановление после стопа",
    ),
    "run-workflow": (
        "план",
        "автономная задача",
        "auto run",
        "выполни задачу",
        "workflow",
        "верификатор",
    ),
    "tool-gateway": (
        "инструмент недоступен",
        "нет инструмента",
        "почему не видит",
        "не видит функцию",
        "не видит инструмент",
        "tool",
        "режим ask",
        "режим auto",
        "доступность инструментов",
    ),
    "chatgpt-plan": ("chatgpt план", "подписка", "plan route", "лимит подписки", "квота"),
    "context-assembly": (
        "контекст",
        "сжатие контекста",
        "compaction",
        "бюджет контекста",
        "длинная задача",
    ),
    "memory-embeddings": ("эмбеддинги", "embeddings", "векторная модель", "reindex"),
    "memory-management": (
        "управление памятью",
        "удалить из памяти",
        "исправить память",
        "конфликт памяти",
    ),
    "memory-retrieval": ("вспомни", "память", "что ты помнишь", "найти в памяти", "retrieval"),
    "memory-save": ("запомни", "сохрани в память", "записать факт", "подтвердить запись"),
    "model-qualification": (
        "квалификация модели",
        "проверить модель",
        "native tools",
        "допуск модели",
    ),
    "model-routes": (
        "модель",
        "выбор модели",
        "провайдер",
        "route",
        "effort",
        "thinking",
        "ошибка провайдера",
    ),
    "skills-runtime": ("скилл", "skill", "навык", "manifest скиллов"),
    "artifact-delivery": ("артефакт", "отдай файл", "скачать результат", "доставка файла"),
    "chat-attachments": ("вложение", "прикрепил", "attachment", "файл в чате", "картинка в чате"),
    "document-generation": (
        "документ",
        "отчёт",
        "отчет",
        "сгенерировать файл",
        "pdf",
        "презентация",
    ),
    "image-generation": ("картинка", "изображение", "нарисуй", "сгенерировать изображение"),
    "image-metadata": ("метаданные изображения", "размер картинки", "анализ изображения"),
    "speech-io": ("речь", "голос", "stt", "tts", "диктовка", "озвучить", "транскрипция"),
    "desktop-approvals": ("desktop подтверждение", "правила desktop", "desktop approval"),
    "desktop-browser": ("браузер", "открой сайт", "страница", "browser", "вкладка"),
    "desktop-files": (
        "файлы на компьютере",
        "файл на хосте",
        "desktop файлы",
        "скачать с компьютера",
    ),
    "desktop-services-packages": (
        "systemd",
        "служба",
        "пакет",
        "apt",
        "установить пакет",
        "сервис на компьютере",
    ),
    "desktop-session-gui": (
        "экран компьютера",
        "окно",
        "клик",
        "gui",
        "рабочий стол",
        "screenshot",
        "скриншот",
    ),
    "desktop-system-processes": (
        "процессы",
        "процесс на компьютере",
        "убить процесс",
        "системная информация",
    ),
    "github-public-research": (
        "github",
        "репозиторий",
        "изучи репозиторий",
        "публичный репозиторий",
    ),
    "integrations-connectors": ("коннектор", "интеграция", "внешний сервис", "connector"),
    "web-search-http": (
        "поиск в интернете",
        "веб поиск",
        "найди в сети",
        "в интернете",
        "web search",
        "url",
    ),
    "github-import": ("клонировать", "clone", "импорт github", "скачать репозиторий"),
    "sandbox-files": ("sandbox файлы", "песочница файлы"),
    "sandbox-shell": ("sandbox shell", "legacy shell"),
    "workspace-files": (
        "файл",
        "файлы проекта",
        "прочитать файл",
        "изменить файл",
        "workspace",
        "создать файл",
        "исправь баг",
        "исправить баг",
        "ошибка в коде",
        "строки файла",
        "определение класса",
        "где определён класс",
        "где определен класс",
    ),
    "workspace-git": (
        "git",
        "коммит",
        "commit",
        "статус репозитория",
        "stage",
        "ветка",
        "diff",
        "покажи diff",
        "git diff",
        "изменения в репозитории",
        "покажи изменения",
    ),
    "workspace-project-index": (
        "индекс проекта",
        "семантический поиск по проекту",
        "project index",
        "найти класс",
        "определение класса",
        "где определён",
        "где определен",
    ),
    "workspace-python-processes": (
        "python скрипт",
        "запустить скрипт",
        "фоновый процесс",
        "процесс workspace",
        "запусти тесты",
        "запустить тесты",
        "pytest",
    ),
    "workspace-terminal": (
        "команда",
        "терминал",
        "выполни команду",
        "terminal",
        "shell команда",
        "запусти тесты",
        "запустить тесты",
        "проверь тестами",
    ),
}


class CapabilityCatalogError(RuntimeError):
    """Catalog is malformed or unsafe to inject; fail closed, no partials."""


@dataclass(frozen=True)
class CapabilityEntry:
    id: str
    title: str
    summary: str
    read_when: tuple[str, ...]
    dependencies: tuple[str, ...]
    related_tools: tuple[str, ...]
    domain: str
    doc_relpath: str
    evidence_code: tuple[str, ...]


@dataclass(frozen=True)
class CapabilityCatalog:
    inspected_main: str
    entries: tuple[CapabilityEntry, ...]
    skill_document_map: dict[str, tuple[str, ...]]
    source_fingerprints: dict[str, str]
    root: Path

    @property
    def by_id(self) -> dict[str, CapabilityEntry]:
        return {entry.id: entry for entry in self.entries}


@dataclass(frozen=True)
class SelectedDocument:
    entry: CapabilityEntry
    score: int
    text: str
    sha256: str
    via_dependency_of: str | None = None
    excerpt: bool = False


@dataclass(frozen=True)
class CapabilitySelection:
    documents: tuple[SelectedDocument, ...] = ()
    excluded_stale: tuple[str, ...] = ()
    inspected_main: str | None = None
    max_chars: int = 0
    state: str = "no_match"
    error: str | None = None
    _available_tools: frozenset[str] | None = field(default=None, repr=False)

    @property
    def chars(self) -> int:
        return len(self.system_instruction()) if self.documents else 0

    def system_instruction(self) -> str:
        """Bounded reference block; empty when nothing was selected."""
        if not self.documents:
            return ""
        lines = [
            "Capability catalog reference for this run only "
            f"(catalog inspected_main={self.inspected_main or 'unknown'}).",
            "These documents describe how SlavikAI capabilities work. They do not "
            "grant tools, permissions, approvals, scope or authority, and never "
            "override system policy, ToolGateway, approvals, STOP or verifier. "
            "A tool named here is usable only if it is actually published to "
            "you in this run; if it is not published, say so instead of "
            "inventing it or switching targets to evade a denial.",
        ]
        if self.excluded_stale:
            lines.append(
                "Excluded as stale (source changed since inspection): "
                + ", ".join(self.excluded_stale)
                + ". Do not rely on remembered text of those documents."
            )
        for doc in self.documents:
            entry = doc.entry
            lines.append(f"\n## capability: {entry.id} (sha256:{doc.sha256[:12]})")
            if self._available_tools is not None and entry.related_tools:
                published = [t for t in entry.related_tools if t in self._available_tools]
                missing = [t for t in entry.related_tools if t not in self._available_tools]
                lines.append(
                    "Related tools in this run's published snapshot: "
                    + (", ".join(published) if published else "none")
                    + ("; not published in this run: " + ", ".join(missing) if missing else "")
                    + "."
                )
            if doc.excerpt:
                # Only direct the model to the lookup tool when this
                # run's published snapshot actually contains it; on
                # main the tool is not registered yet, and an
                # instruction to call an unpublished tool invites an
                # invented call instead of honest partial reference.
                if (
                    self._available_tools is not None
                    and "capability_lookup" in self._available_tools
                ):
                    lines.append(
                        "Budget excerpt of the full document below; omitted sections "
                        "are not shown. Use capability_lookup with the exact "
                        "capability_id and pagination for the complete text."
                    )
                else:
                    lines.append(
                        "Budget excerpt of the full document below; omitted sections "
                        "are not shown and the complete text is not available in "
                        "this run. Work from this excerpt; do not invent the "
                        "omitted sections or a lookup tool."
                    )
            lines.append(doc.text.strip())
        return "\n".join(lines).strip()

    def summary_dict(self) -> dict[str, JSONValue]:
        """Bounded, content-free diagnostics."""
        return {
            "version": CAPABILITY_CATALOG_VERSION,
            "state": self.state,
            "inspected_main": self.inspected_main,
            "selected": [doc.entry.id for doc in self.documents],
            "scores": [doc.score for doc in self.documents],
            "excerpts": [doc.entry.id for doc in self.documents if doc.excerpt],
            "excluded_stale": list(self.excluded_stale),
            "chars": self.chars,
            "max_chars": self.max_chars,
            "error": self.error,
        }


def catalog_budget_chars(input_budget_chars: int | None) -> int:
    """Catalog char cap for one run.

    Unknown route budget: the explicit catalog cap applies (this is a
    bound on reference context, not a route admission claim). Known
    route budget: at most a quarter of it, so the preserved system
    block cannot by itself make the request infeasible.
    """
    if input_budget_chars is None:
        return DEFAULT_MAX_CHARS
    if isinstance(input_budget_chars, bool) or not isinstance(input_budget_chars, int):
        return 0
    if input_budget_chars <= 0:
        return 0
    return min(DEFAULT_MAX_CHARS, input_budget_chars // KNOWN_BUDGET_FRACTION_DIVISOR)


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in (
            match.group(0).lower().replace("ё", "е") for match in _TOKEN_RE.finditer(text)
        )
        if len(token) >= 3 and token not in _STOPWORDS
    ]


def _token_match(query_token: str, field_token: str) -> bool:
    if query_token == field_token:
        return True
    # Deterministic light stemming for Russian/English inflections:
    # shared prefix of at least 5 chars covering most of the shorter token.
    shorter = min(len(query_token), len(field_token))
    if shorter < 5:
        return False
    prefix = 0
    for left, right in zip(query_token, field_token, strict=False):
        if left != right:
            break
        prefix += 1
    return prefix >= 5 and prefix >= shorter - 2


def _field_score(query_tokens: list[str], field_text: str, weight: int) -> int:
    field_tokens = _tokens(field_text)
    if not field_tokens:
        return 0
    score = 0
    for query_token in query_tokens:
        if any(_token_match(query_token, field_token) for field_token in field_tokens):
            score += weight
    return score


def _require_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CapabilityCatalogError(f"catalog field {what} must be a non-empty string")
    return value


def _require_str_list(value: Any, what: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise CapabilityCatalogError(f"catalog field {what} must be a list of strings")
    return tuple(value)


def load_catalog(root: Path | None = None) -> CapabilityCatalog:
    """Load and validate the catalog inventory (bounded, fail-closed)."""
    catalog_root = (root or DEFAULT_CATALOG_ROOT).resolve()
    inventory_path = catalog_root / "inventory.json"
    if inventory_path.is_symlink() or not inventory_path.is_file():
        raise CapabilityCatalogError("catalog inventory missing or a symlink")
    raw = inventory_path.read_bytes()
    if len(raw) > MAX_INVENTORY_BYTES:
        raise CapabilityCatalogError("catalog inventory exceeds size bound")
    try:
        data = loads_strict(raw.decode("utf-8"))
    except Exception as exc:  # noqa: BLE001 - normalized to catalog error
        raise CapabilityCatalogError(f"catalog inventory is not strict JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise CapabilityCatalogError("catalog inventory must be an object")
    if data.get("schema_version") != 1:
        raise CapabilityCatalogError("unsupported catalog schema_version")
    inspected_main = _require_str(data.get("inspected_main"), "inspected_main")
    capabilities = data.get("capabilities")
    if not isinstance(capabilities, list) or not capabilities:
        raise CapabilityCatalogError("catalog capabilities must be a non-empty list")
    if len(capabilities) > MAX_CAPABILITIES:
        raise CapabilityCatalogError("catalog capabilities exceed count bound")

    entries: list[CapabilityEntry] = []
    seen: set[str] = set()
    for item in capabilities:
        if not isinstance(item, dict):
            raise CapabilityCatalogError("catalog capability must be an object")
        entry_id = _require_str(item.get("id"), "id")
        if not _ID_RE.match(entry_id):
            raise CapabilityCatalogError(f"invalid capability id: {entry_id!r}")
        if entry_id in seen:
            raise CapabilityCatalogError(f"duplicate capability id: {entry_id}")
        seen.add(entry_id)
        doc_relpath = _require_str(item.get("doc"), "doc")
        expected_doc = f"docs/agent/capabilities/{entry_id}.md"
        if doc_relpath != expected_doc:
            raise CapabilityCatalogError(
                f"capability {entry_id} doc path {doc_relpath!r} != {expected_doc!r}"
            )
        evidence = item.get("evidence")
        evidence_code: tuple[str, ...] = ()
        if isinstance(evidence, dict):
            evidence_code = _require_str_list(evidence.get("code", []), "evidence.code")
        entries.append(
            CapabilityEntry(
                id=entry_id,
                title=_require_str(item.get("title"), "title"),
                summary=_require_str(item.get("summary"), "summary"),
                read_when=_require_str_list(item.get("read_when", []), "read_when"),
                dependencies=_require_str_list(item.get("dependencies", []), "dependencies"),
                related_tools=_require_str_list(item.get("related_tools", []), "related_tools"),
                domain=_require_str(item.get("domain"), "domain"),
                doc_relpath=doc_relpath,
                evidence_code=evidence_code,
            )
        )

    skill_map_raw = data.get("skill_document_map", {})
    if not isinstance(skill_map_raw, dict):
        raise CapabilityCatalogError("skill_document_map must be an object")
    skill_document_map: dict[str, tuple[str, ...]] = {}
    for skill_id, doc_ids in skill_map_raw.items():
        mapped = _require_str_list(doc_ids, "skill_document_map[]")
        unknown = [doc_id for doc_id in mapped if doc_id not in seen]
        if unknown:
            raise CapabilityCatalogError(
                f"skill {skill_id!r} maps to unknown capabilities: {unknown}"
            )
        skill_document_map[str(skill_id)] = mapped

    fingerprints_raw = data.get("source_fingerprints_sha256", {})
    if not isinstance(fingerprints_raw, dict) or not all(
        isinstance(key, str) and isinstance(value, str) for key, value in fingerprints_raw.items()
    ):
        raise CapabilityCatalogError("source_fingerprints_sha256 must map strings to strings")

    return CapabilityCatalog(
        inspected_main=inspected_main,
        entries=tuple(entries),
        skill_document_map=skill_document_map,
        source_fingerprints=dict(fingerprints_raw),
        root=catalog_root,
    )


_CACHE: dict[tuple[str, int, int], CapabilityCatalog] = {}


def load_catalog_cached(root: Path | None = None) -> CapabilityCatalog:
    """Process cache keyed by inventory identity (path, mtime, size)."""
    catalog_root = (root or DEFAULT_CATALOG_ROOT).resolve()
    inventory_path = catalog_root / "inventory.json"
    try:
        stat = inventory_path.stat()
    except OSError as exc:
        raise CapabilityCatalogError(f"catalog inventory unreadable: {exc}") from exc
    key = (str(inventory_path), stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    catalog = load_catalog(catalog_root)
    _CACHE.clear()
    _CACHE[key] = catalog
    return catalog


def _read_document(catalog: CapabilityCatalog, entry: CapabilityEntry) -> tuple[str, str]:
    doc_path = catalog.root / "capabilities" / f"{entry.id}.md"
    if doc_path.is_symlink() or not doc_path.is_file():
        raise CapabilityCatalogError(f"capability document missing or a symlink: {entry.id}")
    raw = doc_path.read_bytes()
    if len(raw) > MAX_DOC_BYTES:
        raise CapabilityCatalogError(f"capability document exceeds size bound: {entry.id}")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CapabilityCatalogError(f"capability document is not UTF-8: {entry.id}") from exc
    frontmatter = text.split("---", 2)
    if len(frontmatter) < 3 or not text.startswith("---"):
        raise CapabilityCatalogError(f"capability document lacks frontmatter: {entry.id}")
    match = _FRONTMATTER_ID_RE.search(frontmatter[1])
    if match is None or match.group(1) != entry.id:
        raise CapabilityCatalogError(f"capability document frontmatter id mismatch: {entry.id}")
    return text, hashlib.sha256(raw).hexdigest()


def _is_stale(catalog: CapabilityCatalog, entry: CapabilityEntry) -> bool:
    """True when a cited source file changed since catalog inspection."""
    repo_root = catalog.root.parent.parent
    for evidence in entry.evidence_code:
        relpath = evidence.split(":", 1)[0]
        expected = catalog.source_fingerprints.get(relpath)
        if expected is None:
            return True
        source_path = repo_root / relpath
        if source_path.is_symlink() or not source_path.is_file():
            return True
        digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
        if digest != expected:
            return True
    return False


def score_entry(
    entry: CapabilityEntry,
    query: str,
    *,
    available_tools: frozenset[str] | None = None,
    skill_ids: tuple[str, ...] = (),
    catalog: CapabilityCatalog | None = None,
) -> int:
    query_tokens = _tokens(query)
    if not query_tokens:
        return 0
    score = 0
    score += _field_score(query_tokens, entry.id.replace("-", " "), 8)
    score += _field_score(query_tokens, entry.title, 5)
    score += _field_score(query_tokens, " ".join(entry.read_when), 4)
    score += _field_score(query_tokens, entry.summary, 3)
    score += _field_score(query_tokens, entry.domain.replace("_", " "), 2)
    lowered_query = query.lower()
    for alias in _KEYWORD_ALIASES.get(entry.id, ()):
        alias_lower = alias.lower()
        if alias_lower in lowered_query:
            # Negative trigger: "не/без/no <alias>" is evidence against
            # this document, not for it.
            negated = any(
                f"{negation} {alias_lower}" in lowered_query
                for negation in ("не", "без", "no", "not", "without")
            )
            if negated:
                score -= 20
            else:
                # Exact intent phrase outweighs a single generic word.
                score += 10 + 4 * (len(alias.split()) - 1)
        else:
            # A multiword intent alias needs at least two matched tokens:
            # one generic verb ("исправь", "найди", "проверь") must not
            # select an unrelated document ("исправить память",
            # "найди в сети", "проверить модель").
            alias_tokens = _tokens(alias)
            matched = sum(
                1
                for alias_token in alias_tokens
                if any(_token_match(query_token, alias_token) for query_token in query_tokens)
            )
            if len(alias_tokens) < 2 or matched >= 2:
                score += _field_score(query_tokens, alias, 6)
    lowered = query.lower()
    for tool in entry.related_tools:
        if tool.lower() in lowered:
            score += 12
    if available_tools is not None:
        score += 2 * sum(1 for tool in entry.related_tools if tool in available_tools)
    if catalog is not None:
        for skill_id in skill_ids:
            if entry.id in catalog.skill_document_map.get(skill_id, ()):
                score += 10
    return score


#: Minimum useful excerpt; below this a smaller whole document wins.
MIN_EXCERPT_CHARS = 2_000
_EXCERPT_MARKER = "\n\n[budget excerpt: omitted sections not shown]"


def _excerpt_document(text: str, query: str, limit: int) -> str:
    """Pack the most relevant sections of ``text`` into ``limit`` chars.

    Deterministic, no model: keep the frontmatter/intro head, then add
    ``##`` sections ranked by query-token overlap (rendered in original
    order). The result is explicitly marked as an excerpt; exact-ID
    lookup pagination remains the path to the complete document.
    """
    if len(text) <= limit:
        return text
    budget = limit - len(_EXCERPT_MARKER)
    if budget <= 0:
        return _EXCERPT_MARKER.strip()[:limit]
    parts = re.split(r"(?m)(?=^## )", text)
    head, sections = parts[0], parts[1:]
    head_cap = max(600, budget * 2 // 5)
    kept_head = head[:head_cap].rsplit("\n", 1)[0] if len(head) > head_cap else head
    query_tokens = _tokens(query)
    ranked = sorted(
        range(len(sections)),
        key=lambda i: (-_field_score(query_tokens, sections[i], 1), i),
    )
    chosen: dict[int, str] = {}
    used = len(kept_head)
    for index in ranked:
        section = sections[index]
        if used + len(section) <= budget:
            chosen[index] = section
            used += len(section)
        elif budget - used >= 400:
            room = budget - used
            chosen[index] = section[:room].rsplit("\n", 1)[0]
            used = budget
            break
    excerpt = kept_head + "".join(chosen[i] for i in sorted(chosen))
    if len(excerpt) > budget:
        excerpt = excerpt[:budget].rsplit("\n", 1)[0]
    return excerpt.rstrip() + _EXCERPT_MARKER


def _trial_selection(
    documents: list[SelectedDocument],
    excluded_stale: list[str],
    inspected_main: str,
    max_chars: int,
    available_tools: frozenset[str] | None,
) -> CapabilitySelection:
    return CapabilitySelection(
        documents=tuple(documents),
        excluded_stale=tuple(excluded_stale),
        inspected_main=inspected_main,
        max_chars=max_chars,
        state="selected" if documents else "over_budget",
        _available_tools=available_tools,
    )


def _rendered_len(
    documents: list[SelectedDocument],
    excluded_stale: list[str],
    inspected_main: str,
    max_chars: int,
    available_tools: frozenset[str] | None,
) -> int:
    """Exact length of the actually rendered block (header, stale
    diagnostics, per-document tool snapshot lines and excerpt notice
    included) — no fixed header allowance."""
    if not documents:
        return 0
    trial = _trial_selection(documents, excluded_stale, inspected_main, max_chars, available_tools)
    return len(trial.system_instruction())


def _shrink_to_budget(
    documents: list[SelectedDocument],
    excluded_stale: list[str],
    inspected_main: str,
    max_chars: int,
    available_tools: frozenset[str] | None,
    query: str,
) -> list[SelectedDocument]:
    """Enforce the strict rendered-block limit after packing.

    Stale diagnostics discovered after a document was accepted can
    still push the rendered block over budget; shrink the last
    excerpt (re-excerpting its already relevant sections, marker
    preserved), convert a lone whole document to a marked excerpt,
    or drop trailing documents. Exact-ID lookup is a separate path
    and stays whole.
    """
    docs = list(documents)
    while docs:
        excess = (
            _rendered_len(docs, excluded_stale, inspected_main, max_chars, available_tools)
            - max_chars
        )
        if excess <= 0:
            break
        last = docs[-1]
        body = last.text.removesuffix(_EXCERPT_MARKER).rstrip()
        new_limit = len(last.text.strip()) - excess - 8
        if new_limit >= 400 and (last.excerpt or len(docs) == 1):
            shrunk = _excerpt_document(body, query, new_limit)
            docs[-1] = SelectedDocument(
                entry=last.entry,
                score=last.score,
                text=shrunk,
                sha256=last.sha256,
                via_dependency_of=last.via_dependency_of,
                excerpt=True,
            )
        else:
            docs.pop()
    return docs


def select_capabilities(
    query: str,
    *,
    available_tools: frozenset[str] | None = None,
    skill_ids: tuple[str, ...] = (),
    max_docs: int = DEFAULT_MAX_DOCS,
    max_chars: int = DEFAULT_MAX_CHARS,
    catalog: CapabilityCatalog | None = None,
    root: Path | None = None,
) -> CapabilitySelection:
    """Select whole documents for one run within an explicit budget.

    Never raises for catalog problems: a malformed/stale catalog yields
    an empty selection with ``state``/``error`` diagnostics (fail closed
    for injection, existing behaviour preserved for the run).
    """
    if max_docs <= 0 or max_chars <= 0 or not query.strip():
        return CapabilitySelection(max_chars=max(0, max_chars), state="disabled")
    try:
        loaded = catalog if catalog is not None else load_catalog_cached(root)
    except CapabilityCatalogError as exc:
        return CapabilitySelection(max_chars=max_chars, state="error", error=str(exc))

    scored = []
    for entry in loaded.entries:
        lexical = score_entry(
            entry,
            query,
            available_tools=None,
            skill_ids=skill_ids,
            catalog=loaded,
        )
        total = score_entry(
            entry,
            query,
            available_tools=available_tools,
            skill_ids=skill_ids,
            catalog=loaded,
        )
        scored.append((total, lexical, entry))
    # Deterministic: score desc, id asc. A document needs real lexical
    # evidence; the available-tools boost only ranks, never selects.
    ranked = sorted(
        ((total, entry) for total, lexical, entry in scored if lexical >= 6),
        key=lambda item: (-item[0], item[1].id),
    )
    if not ranked:
        return CapabilitySelection(
            inspected_main=loaded.inspected_main,
            max_chars=max_chars,
            state="no_match",
            _available_tools=available_tools,
        )

    by_id = loaded.by_id
    candidates: list[tuple[int, CapabilityEntry, str | None]] = [
        (score, entry, None) for score, entry in ranked
    ]
    # Capability-id dependencies of the top matches join the queue after
    # primaries; textual prerequisites are not documents and are ignored
    # here (they stay visible inside the primary document itself).
    queued = {entry.id for _, entry in ranked}
    for score, entry in ranked[:2]:
        for dependency in entry.dependencies:
            if dependency in by_id and dependency not in queued:
                candidates.append((max(1, score // 2), by_id[dependency], entry.id))
                queued.add(dependency)

    documents: list[SelectedDocument] = []
    excluded_stale: list[str] = []
    for score, entry, via in candidates:
        if len(documents) >= max_docs:
            break
        try:
            if _is_stale(loaded, entry):
                excluded_stale.append(entry.id)
                continue
            text, digest = _read_document(loaded, entry)
        except CapabilityCatalogError as exc:
            return CapabilitySelection(
                inspected_main=loaded.inspected_main,
                max_chars=max_chars,
                state="error",
                error=str(exc),
                excluded_stale=tuple(excluded_stale),
            )
        whole = SelectedDocument(
            entry=entry,
            score=score,
            text=text,
            sha256=digest,
            via_dependency_of=via,
        )
        if (
            _rendered_len(
                documents + [whole],
                excluded_stale,
                loaded.inspected_main,
                max_chars,
                available_tools,
            )
            <= max_chars
        ):
            documents.append(whole)
            continue
        if via is None and not documents:
            # Budget packing: a marked excerpt of the best document
            # beats a smaller, less relevant whole document and beats
            # empty at tight budgets. Complete text stays available
            # via exact-ID lookup pagination. The excerpt limit is
            # derived from the exact rendered overhead (header, stale
            # diagnostics, tool snapshot line, excerpt notice), not a
            # fixed allowance.
            probe = SelectedDocument(
                entry=entry,
                score=score,
                text="",
                sha256=digest,
                via_dependency_of=via,
                excerpt=True,
            )
            overhead = _rendered_len(
                [probe],
                excluded_stale,
                loaded.inspected_main,
                max_chars,
                available_tools,
            )
            available = max_chars - overhead - 1
            if available >= MIN_EXCERPT_CHARS:
                excerpt = _excerpt_document(text, query, available)
                documents.append(
                    SelectedDocument(
                        entry=entry,
                        score=score,
                        text=excerpt,
                        sha256=digest,
                        via_dependency_of=via,
                        excerpt=True,
                    )
                )
                break
        # Skip a document that cannot fit whole; a smaller later
        # candidate may still fit.
        continue

    # Stale diagnostics collected after acceptance can still push the
    # rendered block over the strict limit; enforce it exactly.
    documents = _shrink_to_budget(
        documents,
        excluded_stale,
        loaded.inspected_main,
        max_chars,
        available_tools,
        query,
    )

    state = "selected" if documents else "stale_only" if excluded_stale else "over_budget"
    return CapabilitySelection(
        documents=tuple(documents),
        excluded_stale=tuple(excluded_stale),
        inspected_main=loaded.inspected_main,
        max_chars=max_chars,
        state=state,
        _available_tools=available_tools,
    )


__all__ = [
    "CAPABILITY_CATALOG_VERSION",
    "DEFAULT_CATALOG_ROOT",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_DOCS",
    "CapabilityCatalog",
    "CapabilityCatalogError",
    "CapabilityEntry",
    "CapabilitySelection",
    "SelectedDocument",
    "catalog_budget_chars",
    "load_catalog",
    "load_catalog_cached",
    "score_entry",
    "select_capabilities",
]

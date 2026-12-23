from __future__ import annotations

import heapq
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, cast

import numpy as np
import requests

from llm.strict_json import (
    ResponseBodyTooLarge,
    dumps_strict,
    loads_strict,
    read_bounded_response_body,
    response_json_strict,
)
from shared.models import JSONValue, VectorSearchResult
from shared.sqlite import ThreadLocalSQLiteConnection

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EmbeddingsProvider = Literal["local", "openai"]


@dataclass(frozen=True)
class VectorRecord:
    """One stored derived-index row, exactly as persisted."""

    path: str
    content: str
    embedding: bytes
    meta: dict[str, JSONValue]


DEFAULT_LOCAL_EMBEDDINGS_MODEL = "all-MiniLM-L6-v2"
DEFAULT_OPENAI_EMBEDDINGS_MODEL = "text-embedding-3-small"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com"


class VectorIndex:
    _model_cache: ClassVar[dict[str, SentenceTransformer]] = {}

    def __init__(
        self,
        db_path: str = "memory/vectors.db",
        model_name: str | None = None,
        max_records: int = 5000,
        max_total_records: int = 20000,
        batch_size: int = 32,
        provider: EmbeddingsProvider = "local",
        local_model: str = DEFAULT_LOCAL_EMBEDDINGS_MODEL,
        openai_model: str = DEFAULT_OPENAI_EMBEDDINGS_MODEL,
        openai_api_key: str | Callable[[], str | None] | None = None,
        openai_base_url: str = DEFAULT_OPENAI_BASE_URL,
        openai_timeout_seconds: int = 30,
    ):
        normalized_provider = provider.strip().lower() if isinstance(provider, str) else "local"
        if normalized_provider not in {"local", "openai"}:
            raise ValueError(f"Неизвестный embeddings provider: {provider}")

        selected_local_model = local_model.strip() if isinstance(local_model, str) else ""
        if model_name is not None and isinstance(model_name, str) and model_name.strip():
            selected_local_model = model_name.strip()
        if not selected_local_model:
            selected_local_model = DEFAULT_LOCAL_EMBEDDINGS_MODEL

        selected_openai_model = openai_model.strip() if isinstance(openai_model, str) else ""
        if not selected_openai_model:
            selected_openai_model = DEFAULT_OPENAI_EMBEDDINGS_MODEL

        self.db_path = db_path
        self.provider = cast(EmbeddingsProvider, normalized_provider)
        self.local_model = selected_local_model
        self.openai_model = selected_openai_model
        self.model_name = self.local_model if self.provider == "local" else self.openai_model
        # A callable is a bounded credential handle (ADR-0007): it is
        # invoked on every provider request so an expired/revoked
        # delegation stops working instead of the raw key living in
        # this long-lived index. A plain string keeps direct/local
        # owner construction working.
        self.openai_api_key_source = (
            openai_api_key.strip() or None if isinstance(openai_api_key, str) else openai_api_key
        )
        base = openai_base_url.strip() if isinstance(openai_base_url, str) else ""
        self.openai_base_url = base or DEFAULT_OPENAI_BASE_URL
        self.openai_timeout_seconds = openai_timeout_seconds
        for name, value in (
            ("max_records", max_records),
            ("max_total_records", max_total_records),
            ("batch_size", batch_size),
            ("openai_timeout_seconds", openai_timeout_seconds),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive int")
        self.max_records = max_records
        self.max_total_records = max_total_records
        self.batch_size = batch_size
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = ThreadLocalSQLiteConnection(db_path)
        self.model: SentenceTransformer | None = None
        self._init_db()

    @property
    def openai_api_key(self) -> str | None:
        source = self.openai_api_key_source
        return source() if callable(source) else source

    @classmethod
    def is_local_model_loaded(cls, model_name: str) -> bool:
        return model_name in cls._model_cache

    @classmethod
    def load_local_model(
        cls, model_name: str, *, allow_download: bool = False
    ) -> SentenceTransformer:
        model = cls._model_cache.get(model_name)
        if model is None or allow_download:
            try:
                from sentence_transformers import SentenceTransformer
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(
                    "Local embeddings provider requires sentence-transformers package"
                ) from exc
            model = SentenceTransformer(model_name, local_files_only=not allow_download)
            cls._model_cache[model_name] = model
        return model

    def _init_db(self) -> None:
        cur = self.conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS vectors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                namespace TEXT DEFAULT 'default',
                path TEXT,
                content TEXT,
                embedding BLOB,
                meta TEXT
            )
            """
        )
        # миграция старых схем
        columns = {row[1] for row in cur.execute("PRAGMA table_info(vectors)").fetchall()}
        if "namespace" not in columns:
            cur.execute("ALTER TABLE vectors ADD COLUMN namespace TEXT DEFAULT 'default'")
        if "meta" not in columns:
            cur.execute("ALTER TABLE vectors ADD COLUMN meta TEXT")
        self.conn.commit()

    def index_text(
        self,
        path: str,
        content: str,
        namespace: str = "default",
        meta: dict[str, JSONValue] | None = None,
    ) -> None:
        self._store_text(path, content, namespace, meta, replace_existing=False)

    def encode_text(self, text: str) -> bytes:
        return bytes(self._encode_texts([text])[0].astype(np.float32).tobytes())

    def _store_text(
        self,
        path: str,
        content: str,
        namespace: str,
        meta: dict[str, JSONValue] | None,
        *,
        replace_existing: bool,
    ) -> None:
        if not content.strip():
            if replace_existing:
                self.delete_path(path, namespace=namespace)
            return
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("meta для VectorIndex должно быть словарём")
        embedding = self.encode_text(content)
        with self.conn:
            if replace_existing:
                self.conn.execute(
                    "DELETE FROM vectors WHERE namespace = ? AND path = ?", (namespace, path)
                )
            self.conn.execute(
                "INSERT INTO vectors (namespace, path, content, embedding, meta) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    namespace,
                    path,
                    content[:5000],
                    embedding,
                    dumps_strict(meta or {}, ensure_ascii=False),
                ),
            )
            self._prune_namespace(namespace)
            self._prune_total()

    def upsert_text(
        self,
        path: str,
        content: str,
        namespace: str = "default",
        meta: dict[str, JSONValue] | None = None,
    ) -> None:
        self._store_text(path, content, namespace, meta, replace_existing=True)

    def index_batch(
        self,
        items: list[tuple[str, str]],
        namespace: str = "default",
        meta: dict[str, JSONValue] | None = None,
    ) -> None:
        if not items:
            return
        if meta is not None and not isinstance(meta, dict):
            raise ValueError("meta для VectorIndex должно быть словарём")
        for batch_start in range(0, len(items), self.batch_size):
            batch = items[batch_start : batch_start + self.batch_size]
            paths, texts = zip(*batch, strict=False)
            embeddings = self._encode_texts(list(texts))
            with self.conn:
                for path, content, embedding in zip(paths, texts, embeddings, strict=False):
                    if not content.strip():
                        continue
                    self.conn.execute(
                        "INSERT INTO vectors (namespace, path, content, embedding, meta) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (
                            namespace,
                            path,
                            content[:5000],
                            embedding.astype(np.float32).tobytes(),
                            dumps_strict(meta or {}, ensure_ascii=False),
                        ),
                    )
                self._prune_namespace(namespace)
                self._prune_total()

    def _prune_namespace(self, namespace: str) -> None:
        # Подзапрос вместо fetchall+IN: при большом excess список id
        # превышал лимит SQL-переменных и prune падал внутри транзакции
        # индексации, отравляя namespace навсегда.
        self.conn.execute(
            "DELETE FROM vectors WHERE namespace = ? AND id IN ("
            "SELECT id FROM vectors WHERE namespace = ? "
            "ORDER BY id DESC LIMIT -1 OFFSET ?)",
            (namespace, namespace, self.max_records),
        )

    def _prune_total(self) -> None:
        # Total-cap не вытесняет namespace atoms: это derived-индекс
        # curated memory со своим cap в publish_vector и recovery;
        # индексация code/docs не должна молча сносить векторы атомов
        # (асимметрия Slice 23 закрыта и с этой стороны). Жертвы —
        # только не-atoms строки, самые старые первыми; если лимит
        # превышен одними atoms, здесь ничего не удаляется.
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM vectors")
        total = int(cur.fetchone()[0])
        excess = total - self.max_total_records
        if excess <= 0:
            return
        cur.execute(
            "DELETE FROM vectors WHERE id IN ("
            "SELECT id FROM vectors WHERE namespace != 'atoms' "
            "ORDER BY id ASC LIMIT ?)",
            (excess,),
        )

    def list_namespace(self, namespace: str = "default") -> list[VectorRecord]:
        """All rows of a namespace in deterministic (path, id) order.

        Strict on purpose: a row whose meta is not a JSON object is index
        corruption a rebuild/verify pass must surface, not silently skip
        the way search ranking skips unusable vectors.
        """
        cur = self.conn.cursor()
        cur.execute(
            "SELECT path, content, embedding, meta FROM vectors "
            "WHERE namespace = ? ORDER BY path ASC, id ASC",
            (namespace,),
        )
        records: list[VectorRecord] = []
        for path, content, embedding, meta_json in cur.fetchall():
            try:
                meta = loads_strict(meta_json) if meta_json else {}
            except json.JSONDecodeError as exc:
                raise ValueError(f"vector meta is not valid JSON for {path}: {exc}") from exc
            if not isinstance(meta, dict):
                raise ValueError(f"vector meta is not a JSON object for {path}")
            if embedding is not None and not isinstance(embedding, (bytes, memoryview)):
                raise ValueError(f"vector embedding is not bytes for {path}")
            records.append(
                VectorRecord(
                    path=path or "",
                    content=content or "",
                    embedding=bytes(embedding or b""),
                    meta=meta,
                )
            )
        return records

    def list_namespace_paths(self, namespace: str = "default") -> list[str]:
        """Raw paths of a namespace, tolerant of corrupt meta/NULL path.

        Recovery cleanup must be able to remove exactly the damaged
        rows ``list_namespace`` refuses to parse; NULL paths surface
        as "" so callers can name and delete them.
        """
        cur = self.conn.cursor()
        cur.execute(
            "SELECT path FROM vectors WHERE namespace = ? ORDER BY id ASC",
            (namespace,),
        )
        return [row[0] or "" for row in cur.fetchall()]

    def delete_path(self, path: str, namespace: str = "default") -> int:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM vectors WHERE namespace = ? AND path = ?",
                (namespace, path),
            )
        return int(cur.rowcount)

    def clear_namespace(self, namespace: str = "default") -> int:
        with self.conn:
            cur = self.conn.execute("DELETE FROM vectors WHERE namespace = ?", (namespace,))
        return int(cur.rowcount)

    def search(
        self,
        query: str,
        namespace: str = "default",
        top_k: int = 5,
        *,
        allow_runtime_init: bool = True,
    ) -> list[VectorSearchResult]:
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive int")
        if not query.strip():
            return []
        if not allow_runtime_init and not self.is_runtime_ready():
            return []
        try:
            query_embedding = self._encode_texts([query], allow_runtime_init=allow_runtime_init)[0]
        except RuntimeError:
            if not allow_runtime_init:
                return []
            raise
        if not np.all(np.isfinite(query_embedding)):
            # Повреждённый query embedding: сходство не определено ни
            # для одной строки, честный пустой результат вместо NaN.
            return []
        cur = self.conn.cursor()
        # Bounded scan: namespace может держать max_records строк по
        # 5000 символов, а поиску нужны top_k результатов и snippet из
        # 200 символов. substr в SQL и итерация курсора вместо
        # fetchall не материализуют весь namespace ради top_k.
        cur.execute(
            "SELECT path, substr(content, 1, 200), embedding, meta "
            "FROM vectors WHERE namespace = ?",
            (namespace,),
        )
        # Heap на top_k: (score, -seq) — при равных score раньше
        # встреченная строка выигрывает, как при стабильной сортировке
        # полного списка; seq не даёт сравнивать сами результаты.
        best: list[tuple[float, int, VectorSearchResult]] = []
        seq = 0
        for path, content, emb_blob, meta_json in cur:
            seq += 1
            # Повреждённая строка derived-индекса (NULL path/content/
            # embedding, битый JSON, meta не объект) пропускается, а не
            # роняет поиск и сборку капсулы: чинит её rebuild/verify,
            # где list_namespace строг и называет повреждение проблемой.
            if not path or content is None or not emb_blob:
                continue
            if not isinstance(emb_blob, (bytes, bytearray, memoryview)) or len(emb_blob) % 4:
                continue
            try:
                meta = loads_strict(meta_json) if meta_json else {}
            except (ValueError, TypeError):
                # JSONDecodeError и UnicodeDecodeError (meta-BLOB с
                # невалидным UTF-8) — оба ValueError.
                continue
            if not isinstance(meta, dict):
                continue
            embedding = np.frombuffer(memoryview(emb_blob), dtype=np.float32)
            if query_embedding.shape != embedding.shape:
                continue
            if not np.all(np.isfinite(embedding)):
                # NaN/Inf в derived-строке: similarity не определена,
                # строка пропускается как прочее повреждение (Slice 29),
                # а не продвигает атом с score=NaN.
                continue
            denominator = np.linalg.norm(query_embedding) * np.linalg.norm(embedding)
            if denominator == 0 or not np.isfinite(denominator):
                continue
            similarity = float(np.dot(query_embedding, embedding) / denominator)
            if not np.isfinite(similarity):
                continue
            if len(best) >= top_k and (similarity, -seq) <= (best[0][0], best[0][1]):
                continue
            result = VectorSearchResult(path=path, snippet=content, score=similarity, meta=meta)
            if len(best) < top_k:
                heapq.heappush(best, (similarity, -seq, result))
            else:
                heapq.heapreplace(best, (similarity, -seq, result))
        best.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [item[2] for item in best]

    def ensure_runtime_ready(self) -> None:
        if self.provider == "local":
            self._ensure_local_model()
            return
        if self.provider == "openai":
            if not self.openai_api_key:
                raise RuntimeError(
                    "OpenAI embeddings provider требует API key "
                    "(providers.openai.api_key или OPENAI_API_KEY)."
                )
            return
        raise RuntimeError(f"Неизвестный embeddings provider: {self.provider}")

    def is_runtime_ready(self) -> bool:
        if self.provider == "local":
            return self.model is not None or self.is_local_model_loaded(self.local_model)
        if self.provider == "openai":
            try:
                return bool(self.openai_api_key)
            except PermissionError:
                # Delegation refused: not ready, and the refusal stays
                # explicit on the paths that actually spend the key.
                return False
        return False

    def _ensure_local_model(self) -> SentenceTransformer:
        if self.model is not None:
            return self.model
        try:
            self.model = self.load_local_model(self.local_model)
            return self.model
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"VectorIndex не смог загрузить локальную модель {self.local_model}: {exc}"
            ) from exc

    def _encode_texts(self, texts: list[str], *, allow_runtime_init: bool = True) -> np.ndarray:
        if allow_runtime_init:
            self.ensure_runtime_ready()
        elif not self.is_runtime_ready():
            raise RuntimeError("VectorIndex runtime is not ready")
        if self.provider == "local":
            model: SentenceTransformer
            if allow_runtime_init:
                model = self._ensure_local_model()
            else:
                local_model = self.model or self._model_cache.get(self.local_model)
                if local_model is None:
                    raise RuntimeError("VectorIndex local model is not loaded")
                model = local_model
            raw = model.encode(texts)
            return np.asarray(raw, dtype=np.float32)
        return self._encode_openai(texts)

    def _encode_openai(self, texts: list[str]) -> np.ndarray:
        api_key = self.openai_api_key
        if not api_key:
            raise RuntimeError(
                "OpenAI embeddings provider требует API key "
                "(providers.openai.api_key или OPENAI_API_KEY)."
            )
        endpoint = self._openai_embeddings_endpoint()
        try:
            response = requests.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={"model": self.openai_model, "input": texts},
                timeout=self.openai_timeout_seconds,
                stream=True,
                # Redirect не следует ни один provider-вызывающий: 307/308
                # переотправил бы POST с текстами на redirect-target, а
                # 3xx-тело не должно парситься как успешные векторы.
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"OpenAI embeddings request failed: {exc}") from exc

        if response.status_code >= 300:
            # Error body is bounded like the success body; an oversize
            # body or a transport drop while reading it must not mask
            # the HTTP status itself.
            try:
                error_body = read_bounded_response_body(response)
            except (ResponseBodyTooLarge, requests.RequestException):
                error_body = b""
            message = (
                error_body.decode("utf-8", errors="replace").strip()
                or f"HTTP {response.status_code}"
            )
            try:
                payload = loads_strict(error_body) if error_body.strip() else None
            except Exception:  # noqa: BLE001
                payload = None
            if isinstance(payload, dict):
                error_raw = payload.get("error")
                if isinstance(error_raw, dict):
                    details = error_raw.get("message")
                    if isinstance(details, str) and details.strip():
                        message = details.strip()
            response.close()
            raise RuntimeError(
                f"OpenAI embeddings request failed ({response.status_code}): {message[:500]}"
            )

        try:
            payload = response_json_strict(response)
        except ValueError as exc:
            # Тело дошло целиком, но не парсится (включая пустое и
            # oversize): requests JSONDecodeError — ValueError и
            # RequestException одновременно, порядок важен.
            raise RuntimeError(f"OpenAI embeddings JSON parse failed: {exc}") from exc
        except requests.RequestException as exc:
            # Обрыв чтения тела после принятого запроса: исход неизвестен
            # (embeddings могли выполниться и оплатиться), это не parse
            # error и не повод молча повторять как сетевую ошибку.
            raise RuntimeError(
                "OpenAI embeddings request failed: transport error reading "
                f"response body, outcome unknown: {exc}"
            ) from exc
        finally:
            response.close()

        if not isinstance(payload, dict):
            raise RuntimeError("OpenAI embeddings returned unexpected payload type")
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError("OpenAI embeddings payload missing data[]")

        # Порядок data[] не гарантирован: index — единственный ключ
        # соответствия тексту; bool/NaN/Inf и разная размерность —
        # повреждённый ответ, а не вектор для derived index.
        indexed: dict[int, list[float]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise RuntimeError("OpenAI embeddings payload has invalid item type")
            index = item.get("index")
            if isinstance(index, bool) or not isinstance(index, int) or index in indexed:
                raise RuntimeError("OpenAI embeddings payload has invalid index")
            emb_raw = item.get("embedding")
            if not isinstance(emb_raw, list) or not emb_raw:
                raise RuntimeError("OpenAI embeddings payload item missing embedding[]")
            vector: list[float] = []
            for value in emb_raw:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise RuntimeError("OpenAI embeddings payload contains non-numeric vector")
                try:
                    number = float(value)
                except OverflowError as exc:
                    raise RuntimeError(
                        "OpenAI embeddings payload contains non-finite vector"
                    ) from exc
                # Вектор хранится float32: конечный float64 за его
                # диапазоном стал бы inf в derived index.
                if not math.isfinite(number) or abs(number) > 3.4028235e38:
                    raise RuntimeError("OpenAI embeddings payload contains non-finite vector")
                vector.append(number)
            indexed[index] = vector
        if sorted(indexed) != list(range(len(texts))):
            raise RuntimeError("OpenAI embeddings payload index set does not match input")
        vectors = [indexed[i] for i in range(len(texts))]
        if len({len(vector) for vector in vectors}) > 1:
            raise RuntimeError("OpenAI embeddings payload has inconsistent dimensions")

        if len(vectors) != len(texts):
            raise RuntimeError(
                "OpenAI embeddings returned unexpected vector count: "
                f"expected {len(texts)}, got {len(vectors)}"
            )
        return np.asarray(vectors, dtype=np.float32)

    def _openai_embeddings_endpoint(self) -> str:
        base = self.openai_base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/embeddings"
        return f"{base}/v1/embeddings"

    def close(self) -> None:
        self.conn.close()

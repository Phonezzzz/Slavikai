"""Range contract for download representations as a class (E08).

The conditional-request slice honestly left ``Range`` outside its
refusal: RFC 9110 lets a server ignore it, so a download resume
received the full 200 and kept working -- by re-downloading every
byte.  ``If-Range`` was refused because the range it conditions was
never evaluated.  This slice evaluates the range on the three
download routes (session file, artifact, artifacts download-all --
the variable-type representations of the Accept registry), so an
interrupted download resumes and a media client can seek:

- a full download advertises ``Accept-Ranges: bytes``;
- one satisfiable ``bytes`` range (closed, open-ended or suffix)
  answers 206 with exactly those bytes and ``Content-Range``;
- an unsatisfiable range answers a typed 416
  ``range_not_satisfiable`` with ``Content-Range: bytes */<len>``;
- a malformed range, an unknown unit or a multi-range declaration
  answers a typed 400 ``invalid_range`` -- stricter than RFC 9110's
  ignore rule, the same stance as the other declared-intent gates:
  a declaration this API does not honour is an explicit refusal,
  never a silent full body the client splices onto its partial
  file.  The declared value is never echoed;
- the download-all zip is byte-deterministic across generations
  (fixed entry timestamps), so a resumed range splices onto the
  same archive it started from instead of a fresh generation.

Honestly outside the class: ``Range`` on JSON machine routes keeps
being ignored (RFC 9110 MAY-ignore, pinned by the conditional
contract test), the TTS POST re-synthesises per request so a range
over its answer has no stable representation to resume, document
and static surfaces keep the file response's own range handling,
and ``If-Range`` stays refused by the conditional gate -- no
validator is emitted, so the condition is still not evaluated.
Auth and the earlier gates keep precedence; a range refusal is a
typed error JSON like every other handler refusal.
"""

from __future__ import annotations

import ast
import asyncio
import io
import zipfile
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer

from config.http_server_config import HttpAuthConfig
from server.http_api import create_app
from server.ui_session_storage import InMemoryUISessionStorage
from tests.ui_api.fakes import DummyAgent

ROOT = Path(__file__).resolve().parent.parent
HELPER_MODULE = ROOT / "server" / "http" / "common" / "responses.py"
SESSIONS_HANDLER = ROOT / "server" / "http" / "handlers" / "sessions.py"


def _local_bypass_app():  # type: ignore[no-untyped-def]
    return create_app(
        agent=DummyAgent(),
        max_request_bytes=1_000_000,
        ui_storage=InMemoryUISessionStorage(),
        auth_config=HttpAuthConfig(api_token="", allow_unauth_local=True),
    )


def _artifact(artifact_id: str, file_name: str, content: str) -> dict[str, object]:
    return {
        "id": artifact_id,
        "kind": "output",
        "artifact_kind": "file",
        "title": file_name,
        "content": content or file_name,
        "file_name": file_name,
        "file_ext": file_name.rsplit(".", 1)[-1],
        "file_content": content,
        "display_target": "canvas",
    }


async def _seeded_client(tmp_path: Path) -> tuple[TestClient, str, str]:
    """Client plus (multi-artifact session, single-artifact session)."""
    (tmp_path / "report.txt").write_bytes(b"0123456789ABCDEF")
    client = TestClient(TestServer(_local_bypass_app()))
    await client.start_server()
    hub = client.app["ui_hub"]
    session_id = await hub.create_session("local_unauth")
    hub._sessions[session_id].workspace_root = str(tmp_path)
    await hub.merge_session_files(session_id, ["report.txt"])
    await hub.append_session_artifact(session_id, _artifact("art-a", "a.txt", "0123456789"))
    await hub.append_session_artifact(session_id, _artifact("art-b", "b.txt", "abcdef"))
    single_id = await hub.create_session("local_unauth")
    await hub.append_session_artifact(single_id, _artifact("only", "only.txt", "0123456789"))
    return client, session_id, single_id


def test_full_downloads_advertise_ranges_and_keep_their_contract(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, single_id = await _seeded_client(tmp_path)
        try:
            for url, expected in (
                (
                    f"/ui/api/sessions/{session_id}/files/download?path=report.txt",
                    b"0123456789ABCDEF",
                ),
                (f"/ui/api/sessions/{session_id}/artifacts/art-a/download", b"0123456789"),
                (f"/ui/api/sessions/{single_id}/artifacts/download-all", b"0123456789"),
            ):
                resp = await client.get(url)
                assert resp.status == 200, url
                assert resp.headers.get("Accept-Ranges") == "bytes", url
                assert "Content-Range" not in resp.headers, url
                assert "attachment" in resp.headers.get("Content-Disposition", ""), url
                assert await resp.read() == expected, url
            archive = await client.get(
                f"/ui/api/sessions/{session_id}/artifacts/download-all?format=zip"
            )
            assert archive.status == 200
            assert archive.headers.get("Accept-Ranges") == "bytes"
            assert archive.headers.get("Content-Type") == "application/zip"
        finally:
            await client.close()

    asyncio.run(run())


def test_single_ranges_answer_exactly_those_bytes(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, _ = await _seeded_client(tmp_path)
        try:
            url = f"/ui/api/sessions/{session_id}/artifacts/art-a/download"
            cases = (
                ("bytes=0-3", b"0123", "bytes 0-3/10"),
                ("bytes=4-", b"456789", "bytes 4-9/10"),
                ("bytes=-3", b"789", "bytes 7-9/10"),
                ("bytes=0-999", b"0123456789", "bytes 0-9/10"),
                ("bytes=-999", b"0123456789", "bytes 0-9/10"),
                ("bytes=9-9", b"9", "bytes 9-9/10"),
                ("Bytes=2-4", b"234", "bytes 2-4/10"),
                # Leading zeros carry no magnitude, however long the
                # padding: the declared bound is the small number.
                ("bytes=0-0000000000000000001", b"01", "bytes 0-1/10"),
                ("bytes=0000000000000000001-", b"123456789", "bytes 1-9/10"),
                ("bytes=-0000000000000000003", b"789", "bytes 7-9/10"),
                ("bytes=0000000000000000000-0000000000000000000", b"0", "bytes 0-0/10"),
            )
            for header, expected, content_range in cases:
                resp = await client.get(url, headers={"Range": header})
                assert resp.status == 206, header
                assert resp.headers.get("Content-Range") == content_range, header
                assert resp.headers.get("Accept-Ranges") == "bytes", header
                assert resp.headers.get("Content-Length") == str(len(expected)), header
                assert "attachment" in resp.headers.get("Content-Disposition", ""), header
                assert await resp.read() == expected, header

            # The session-file download is the same class.
            file_resp = await client.get(
                f"/ui/api/sessions/{session_id}/files/download?path=report.txt",
                headers={"Range": "bytes=10-"},
            )
            assert file_resp.status == 206
            assert file_resp.headers.get("Content-Range") == "bytes 10-15/16"
            assert await file_resp.read() == b"ABCDEF"

            # HEAD mirrors GET headers without the body.
            head = await client.head(url, headers={"Range": "bytes=0-3"})
            assert head.status == 206
            assert head.headers.get("Content-Range") == "bytes 0-3/10"
            assert head.headers.get("Content-Length") == "4"
            assert await head.read() == b""
        finally:
            await client.close()

    asyncio.run(run())


def test_download_all_zip_is_deterministic_and_resumable(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, _ = await _seeded_client(tmp_path)
        try:
            url = f"/ui/api/sessions/{session_id}/artifacts/download-all?format=zip"
            first = await (await client.get(url)).read()
            second = await (await client.get(url)).read()
            # A resume splices onto the archive it started from: the
            # generated zip must not change between generations.
            assert first == second
            with zipfile.ZipFile(io.BytesIO(first)) as archive:
                assert set(archive.namelist()) == {"a.txt", "b.txt"}
                assert archive.read("a.txt") == b"0123456789"

            split = len(first) // 2
            head = await client.get(url, headers={"Range": f"bytes=0-{split - 1}"})
            assert head.status == 206
            assert head.headers.get("Content-Range") == f"bytes 0-{split - 1}/{len(first)}"
            tail = await client.get(url, headers={"Range": f"bytes={split}-"})
            assert tail.status == 206
            assert await head.read() + await tail.read() == first
        finally:
            await client.close()

    asyncio.run(run())


def test_unsatisfiable_ranges_are_typed_416(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, _ = await _seeded_client(tmp_path)
        try:
            url = f"/ui/api/sessions/{session_id}/artifacts/art-a/download"
            for header in ("bytes=10-", "bytes=10-20", "bytes=999999999999999999999-"):
                resp = await client.get(url, headers={"Range": header})
                assert resp.status == 416, header
                assert resp.headers.get("Content-Range") == "bytes */10", header
                assert resp.headers.get("Accept-Ranges") == "bytes", header
                body = await resp.json()
                assert body["error"]["code"] == "range_not_satisfiable", header
                assert header not in body["error"]["message"], header

        finally:
            await client.close()

    asyncio.run(run())


def test_malformed_and_multi_ranges_are_typed_400(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, _ = await _seeded_client(tmp_path)
        try:
            url = f"/ui/api/sessions/{session_id}/artifacts/art-a/download"
            for header in (
                "items=0-1",
                "bytes=",
                "bytes=-",
                "bytes=5-3",
                "bytes=-0",
                "bytes=0-1,3-4",
                "bytes=abc-def",
                "bytes=0-1;q=0.5",
                "bytes=0 - 1x",
                "bytes=0 -1",
                "bytes =0-1",
                "",
            ):
                resp = await client.get(url, headers={"Range": header})
                assert resp.status == 400, repr(header)
                body = await resp.json()
                assert body["error"]["code"] == "invalid_range", repr(header)
                if header:
                    assert header not in body["error"]["message"], repr(header)
        finally:
            await client.close()

    asyncio.run(run())


def test_range_precedence_and_outside_the_class(tmp_path: Path) -> None:
    async def run() -> None:
        client, session_id, _ = await _seeded_client(tmp_path)
        try:
            url = f"/ui/api/sessions/{session_id}/artifacts/art-a/download"
            # If-Range is still a condition nobody evaluates: the
            # conditional gate refuses it before the handler, range
            # or not.
            conditioned = await client.get(url, headers={"Range": "bytes=0-1", "If-Range": '"abc"'})
            assert conditioned.status == 400
            assert (await conditioned.json())["error"]["code"] == (
                "unsupported_conditional_request"
            )

            # Accept still judges the actual download representation.
            refused = await client.get(url, headers={"Range": "bytes=0-1", "Accept": "text/csv"})
            assert refused.status == 406

            # JSON machine routes keep ignoring Range (RFC MAY-ignore).
            folders = await client.get("/ui/api/folders", headers={"Range": "bytes=0-1"})
            assert folders.status == 200
            assert "Content-Range" not in folders.headers
        finally:
            await client.close()

    asyncio.run(run())


def test_helper_refuses_duplicate_range_headers_and_huge_digits() -> None:
    from aiohttp.test_utils import make_mocked_request
    from multidict import CIMultiDict

    from server.http.common.responses import download_response

    duplicate = make_mocked_request(
        "GET",
        "/download",
        headers=CIMultiDict([("Range", "bytes=0-1"), ("Range", "bytes=2-3")]),
    )
    refused = download_response(
        duplicate, body=b"0123456789", content_type="text/plain", filename="a.txt"
    )
    assert refused.status == 400

    huge_end = make_mocked_request("GET", "/download", headers={"Range": f"bytes=0-{'9' * 5000}"})
    clamped = download_response(
        huge_end, body=b"0123456789", content_type="text/plain", filename="a.txt"
    )
    assert clamped.status == 206
    assert clamped.headers.get("Content-Range") == "bytes 0-9/10"

    empty = make_mocked_request("GET", "/download", headers={"Range": "bytes=0-"})
    unsatisfiable = download_response(
        empty, body=b"", content_type="text/plain", filename="empty.txt"
    )
    assert unsatisfiable.status == 416
    assert unsatisfiable.headers.get("Content-Range") == "bytes */0"

    huge_suffix = make_mocked_request("GET", "/download", headers={"Range": f"bytes=-{'9' * 5000}"})
    whole = download_response(
        huge_suffix, body=b"0123456789", content_type="text/plain", filename="a.txt"
    )
    assert whole.status == 206
    assert whole.headers.get("Content-Range") == "bytes 0-9/10"


def test_range_reads_live_in_the_one_helper() -> None:
    """Guard: no download site grows its own range handling."""
    sites: dict[str, set[str]] = {}
    for path in sorted((ROOT / "server").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value in (
                "Range",
                "Content-Range",
                "Accept-Ranges",
            ):
                sites.setdefault(str(path.relative_to(ROOT)), set()).add(str(node.value))
    assert sites, "empty scan: the range contract sites vanished"
    assert set(sites) == {str(HELPER_MODULE.relative_to(ROOT))}, sites
    assert sites[str(HELPER_MODULE.relative_to(ROOT))] == {
        "Range",
        "Content-Range",
        "Accept-Ranges",
    }

    tree = ast.parse(SESSIONS_HANDLER.read_text(encoding="utf-8"))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "download_response"
    ]
    # Session file, artifact, download-all single and download-all zip.
    assert len(calls) == 4

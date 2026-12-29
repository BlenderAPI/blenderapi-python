"""Zero-dependency HTTP client and .blend preflight helper for BlenderAPI."""

from __future__ import annotations

import hashlib
import gzip
import http.client
import json
import os
import random
import re
import shutil
import ssl
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable, Optional

DEFAULT_BASE_URL = "https://blenderapi.com"
MAX_INLINE_UPLOAD_BYTES = 50 * 1024 * 1024
MAX_UPLOAD_BYTES = 5 * 1024 * 1024 * 1024
MULTIPART_PART_BYTES = 16 * 1024 * 1024
DEFAULT_UPLOAD_CONCURRENCY = 6
MAX_UPLOAD_CONCURRENCY = 16
ZSTD_MIN_BYTES = 4 * 1024 * 1024
USER_AGENT = "blenderapi-py/0.1.0"
_IDLE_TIMEOUT_SEC = 60.0
_EARLY_RESPONSE_TIMEOUT_SEC = 5.0
_PART_MAX_ATTEMPTS = 9
_RETRY_BASE_SEC = 0.1
_RETRY_MAX_SEC = 8.0
_SEND_CHUNK_BYTES = 64 * 1024
_FRAME_DOWNLOAD_CONCURRENCY = 6
_FRAME_DOWNLOAD_ATTEMPTS = 4

FEEDBACK_CATEGORIES = frozenset(
    {"bug", "slow", "visual", "billing", "feature", "praise", "scale", "pulse", "other"}
)
FEEDBACK_SPEED_SENTIMENTS = frozenset({"fast", "ok", "slow"})
FEEDBACK_COST_SENTIMENTS = frozenset({"great_value", "ok", "expensive"})
FEEDBACK_OUTPUT_SENTIMENTS = frozenset({"nailed_it", "ok", "off", "broken"})
FEEDBACK_STATUSES = frozenset({"received", "triaged", "in_progress", "shipped", "wont_fix"})
FEEDBACK_MODES = frozenset({"ask", "auto", "off"})

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}
_V5_HEADER_RE = re.compile(rb"^BLENDER\d{2}[-_]\d{2}[vV](\d{4})")
_V4_HEADER_RE = re.compile(rb"^BLENDER[-_][vV](\d{3})")


class BlenderAPIError(RuntimeError):
    """Raised when BlenderAPI returns an HTTP error or invalid payload."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


def validate_api_base_url(raw_url: Optional[str]) -> str:
    cleaned = str(raw_url or DEFAULT_BASE_URL).strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "https" and host:
        return cleaned
    if parsed.scheme == "http" and host in _LOOPBACK_HOSTS:
        return cleaned
    raise ValueError(
        "API URL must use https:// (http:// is allowed only for localhost/127.0.0.1/::1)"
    )


def parse_blend_header(header: bytes) -> tuple[str, Optional[str]]:
    """Inspect .blend magic bytes without executing Blender or scripts."""
    if header.startswith(b"BLENDER"):
        match = _V5_HEADER_RE.match(header) or _V4_HEADER_RE.match(header)
        if not match:
            return "raw", None
        # Headers store major * 100 + minor, never the patch level: v405 is 4.5 and v0503 is 5.3.
        major, minor = divmod(int(match.group(1)), 100)
        return "raw", f"{major}.{minor}"
    if len(header) >= 2 and header[:2] == b"\x1f\x8b":
        return "gzip", None
    if len(header) >= 4 and header[:4] == b"\x28\xb5\x2f\xfd":
        return "zstd", None
    raise ValueError(
        "File is not a valid Blender .blend (expected BLENDER, gzip, or zstd header)"
    )


def _peek_compressed_header(path: Path, fmt: str) -> bytes:
    if fmt == "gzip":
        try:
            with gzip.open(path, "rb") as fh:
                return fh.read(32)
        except Exception:
            return b""
    if fmt == "zstd":
        binary = shutil.which("zstd")
        if not binary:
            try:
                import zstandard  # type: ignore
                with path.open("rb") as inp:
                    with zstandard.ZstdDecompressor().stream_reader(inp) as reader:
                        return reader.read(32)
            except Exception:
                return b""
        try:
            with subprocess.Popen([binary, "-d", "-q", "-c", str(path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
                data = proc.stdout.read(32) if proc.stdout else b""
                proc.terminate()
                proc.wait(timeout=1)
                return data
        except Exception:
            return b""
    return b""


def inspect_blend_file(file_path: str | os.PathLike[str], max_bytes: int = MAX_UPLOAD_BYTES) -> dict[str, Any]:
    """Validate .blend magic bytes and compute SHA-256 without executing Blender."""
    abs_path = Path(file_path).resolve()
    if not abs_path.is_file():
        raise ValueError(f"Not a file: {abs_path}")
    size = abs_path.stat().st_size
    if size == 0:
        raise ValueError("Scene file is empty")
    if size > max_bytes:
        raise ValueError(f"Scene file exceeds {max_bytes} byte limit ({size} bytes)")

    with abs_path.open("rb") as fh:
        header = fh.read(24)
        fmt, blender_version = parse_blend_header(header)
        digest = hashlib.sha256()
        digest.update(header)
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)

    if blender_version is None and fmt in {"gzip", "zstd"}:
        try:
            _, blender_version = parse_blend_header(_peek_compressed_header(abs_path, fmt))
        except ValueError:
            blender_version = None

    hex_digest = digest.hexdigest()
    return {
        "path": str(abs_path),
        "filename": abs_path.name,
        "directory": str(abs_path.parent),
        "bytes": size,
        "format": fmt,
        "blender_version": blender_version or "auto",
        "sha256": f"sha256:{hex_digest}",
        "sha256_hex": hex_digest,
    }


def validate_concurrency(value: int = DEFAULT_UPLOAD_CONCURRENCY) -> int:
    value = int(value)
    if value < 1 or value > MAX_UPLOAD_CONCURRENCY:
        raise ValueError(f"concurrency must be an integer between 1 and {MAX_UPLOAD_CONCURRENCY}")
    return value


def normalize_compression(value: str = "auto") -> str:
    value = str(value or "auto").strip().lower()
    if value not in {"auto", "zstd", "none"}:
        raise ValueError("compression must be auto, zstd, or none")
    return value


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _compress_zstd(source: Path, target: Path) -> bool:
    binary = shutil.which("zstd")
    if binary:
        try:
            with target.open("wb") as output:
                completed = subprocess.run(
                    [binary, "-3", "--threads=0", "-q", "-c", str(source)],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    check=False,
                )
            if completed.returncode == 0:
                return True
        except OSError:
            pass
    try:
        import zstandard  # type: ignore

        compressor = zstandard.ZstdCompressor(level=3)
        with source.open("rb") as inp, target.open("wb") as output:
            with compressor.stream_writer(output) as writer:
                while chunk := inp.read(1024 * 1024):
                    writer.write(chunk)
        return True
    except (ImportError, OSError, RuntimeError):
        return False


def _prepare_upload_artifact(inspected: dict[str, Any], compression: str) -> dict[str, Any]:
    mode = normalize_compression(compression)
    raw = {
        "path": Path(inspected["path"]),
        "bytes": int(inspected["bytes"]),
        "format": inspected["format"],
        "sha256_hex": inspected["sha256_hex"],
        "cleanup": lambda: None,
    }
    if mode == "none" or inspected["format"] != "raw" or int(inspected["bytes"]) <= ZSTD_MIN_BYTES:
        return raw
    fd, name = tempfile.mkstemp(prefix="blenderapi-", suffix=".blend.zst")
    os.close(fd)
    target = Path(name)
    accepted = False
    try:
        if not _compress_zstd(Path(inspected["path"]), target):
            if mode == "zstd":
                raise RuntimeError("zstd binary or zstandard module is unavailable")
            return raw
        size = target.stat().st_size
        with target.open("rb") as fh:
            magic = fh.read(4)
        if size >= int(inspected["bytes"]) * 0.95 or magic != b"\x28\xb5\x2f\xfd":
            return raw
        accepted = True
        return {
            "path": target,
            "bytes": size,
            "format": "zstd",
            "sha256_hex": _hash_file(target),
            "cleanup": lambda: target.unlink(missing_ok=True),
        }
    except Exception as exc:
        if mode == "zstd":
            raise RuntimeError(f"zstd compression requested but unavailable or failed: {exc}") from exc
        return raw
    finally:
        if not accepted:
            target.unlink(missing_ok=True)


def _read_exact_part(path: Path, offset: int, length: int, part_number: int) -> bytes:
    data = bytearray()
    with path.open("rb") as fh:
        fh.seek(offset)
        while len(data) < length:
            chunk = fh.read(length - len(data))
            if not chunk:
                raise BlenderAPIError(f"Unexpected EOF while reading multipart part {part_number}")
            data.extend(chunk)
    return bytes(data)


def _file_chunks(path: Path) -> Iterable[bytes]:
    with path.open("rb") as fh:
        while chunk := fh.read(_SEND_CHUNK_BYTES):
            yield chunk


def _put_with_idle_timeout(
    url: str, headers: dict[str, str], chunks: Iterable[bytes], idle_sec: float
) -> tuple[int, str, str]:
    """PUT a body, raising a timeout only when no bytes move for ``idle_sec``. Returns (status, etag, text).

    ``socket.sendall`` applies its timeout to the whole buffer, so the body goes out in small chunks to
    keep a slow but steady uplink alive. ``headers`` must carry Content-Length: presigned URLs reject
    chunked framing.
    """
    parsed = urllib.parse.urlparse(url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port, timeout=idle_sec)
    started = time.monotonic()
    try:
        conn.putrequest("PUT", (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else ""))
        for name, value in headers.items():
            conn.putheader(name, value)
        conn.endheaders()
        try:
            for chunk in chunks:
                conn.send(chunk)
        except OSError as send_error:
            # A server that rejects early (403) may stop reading; prefer its answer over the broken pipe.
            try:
                if conn.sock is None:
                    raise send_error
                conn.sock.settimeout(min(idle_sec, _EARLY_RESPONSE_TIMEOUT_SEC))
                response = conn.getresponse()
            except (OSError, http.client.HTTPException):
                raise send_error
        else:
            # The last bytes drain from socket buffers unseen, so allow them as long as the rest took.
            conn.sock.settimeout(max(idle_sec, time.monotonic() - started))
            response = conn.getresponse()
        try:
            text = response.read().decode("utf-8", errors="replace")
        except (OSError, http.client.HTTPException):
            text = ""
        return response.status, (response.getheader("ETag") or "").strip(), text
    finally:
        conn.close()


def _is_transient(exc: Exception) -> bool:
    if isinstance(exc, BlenderAPIError):
        return exc.status_code is not None and (exc.status_code == 429 or exc.status_code >= 500)
    if isinstance(exc, ssl.SSLCertVerificationError):
        return False
    return isinstance(exc, (OSError, http.client.BadStatusLine, http.client.IncompleteRead))


def _retry_delay(attempt: int) -> float:
    return min(_RETRY_MAX_SEC, _RETRY_BASE_SEC * (2**attempt)) + random.uniform(0, 0.05)


def _normalize_sha256(raw: Optional[str]) -> str:
    value = str(raw or "").strip().lower()
    return value if not value or value.startswith("sha256:") else f"sha256:{value}"


def _download_file(
    url: str, dest: Path, expected_sha256: Optional[str], label: str, timeout_sec: float
) -> dict[str, Any]:
    """Stream ``url`` to ``dest``, which only appears once complete.

    A hash mismatch raises. Without an expected hash the file is kept and ``verified`` is False.
    """
    validate_api_base_url(url)
    tmp = dest.with_name(f"{dest.name}.tmp-{uuid.uuid4().hex}")
    digest = hashlib.sha256()
    size = 0
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout_sec
        ) as resp:
            if dest.suffix.lower() in {".png", ".zip"} and "json" in resp.headers.get("Content-Type", "").lower():
                raise BlenderAPIError(f"Download for {label} returned JSON instead of an image or ZIP")
            with tmp.open("wb") as fh:
                while chunk := resp.read(1024 * 1024):
                    fh.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
            length = resp.headers.get("Content-Length")
            if length is not None and size != int(length):
                raise ConnectionResetError(f"Download for {label} ended after {size} of {length} bytes")
        sha256 = f"sha256:{digest.hexdigest()}"
        expected = _normalize_sha256(expected_sha256)
        if expected and sha256 != expected:
            raise BlenderAPIError(f"SHA-256 verification failed for {label}: expected {expected}, got {sha256}")
        tmp.replace(dest)
        return {"bytes": size, "sha256": sha256, "verified": bool(expected)}
    except urllib.error.HTTPError as exc:
        exc.close()
        raise BlenderAPIError(f"Download failed for {label} (HTTP {exc.code})", status_code=exc.code) from exc
    finally:
        tmp.unlink(missing_ok=True)


def _parse_manifest_frames(raw: bytes, label: str) -> list[dict[str, Any]]:
    try:
        manifest = json.loads(raw)
    except ValueError as exc:
        raise BlenderAPIError(f"Output manifest for {label} is not valid JSON") from exc
    frames = manifest.get("frames") if isinstance(manifest, dict) else None
    numbers = [f.get("frame_num") if isinstance(f, dict) else None for f in frames] if isinstance(frames, list) else []
    if (
        not numbers
        or not all(type(n) is int and n >= 0 for n in numbers)
        or len(set(numbers)) != len(numbers)
    ):
        raise BlenderAPIError(f"Output manifest for {label} has no valid frame list")
    return frames


class BlenderAPIClient:
    """Thin stdlib-only client for the BlenderAPI REST control plane."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = DEFAULT_BASE_URL,
        timeout_sec: float = 60.0,
    ):
        self.api_key = (api_key or os.environ.get("BLENDERAPI_API_TOKEN") or "").strip()
        self.base_url = validate_api_base_url(base_url)
        self.timeout_sec = timeout_sec

    def _require_key(self) -> str:
        if not self.api_key:
            raise ValueError("API token required (pass api_key or set BLENDERAPI_API_TOKEN)")
        return self.api_key

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        auth: bool = True,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Accept": "application/json", "User-Agent": USER_AGENT}
        if auth:
            headers["Authorization"] = f"Bearer {self._require_key()}"
        data: Optional[bytes] = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            exc.close()
            raise BlenderAPIError(
                f"BlenderAPI {method} {path} failed (HTTP {exc.code}): {err_body}",
                status_code=exc.code,
                body=err_body,
            ) from exc

    def me(self) -> dict[str, Any]:
        return self._request_json("GET", "/v1/auth/me")

    def resolve_project_id(self, project_id: Optional[str] = None) -> str:
        if project_id and project_id.strip():
            return project_id.strip()
        env_project = (os.environ.get("BLENDERAPI_PROJECT_ID") or "").strip()
        if env_project:
            return env_project
        me = self.me()
        resolved = me.get("default_project_id") or (
            me.get("projects")[0].get("id") if me.get("projects") else None
        )
        if not resolved:
            raise BlenderAPIError("No project found for API key; pass project_id")
        return str(resolved)

    def upload_scene(
        self,
        file_path: str | os.PathLike[str],
        project_id: Optional[str] = None,
        *,
        concurrency: int = DEFAULT_UPLOAD_CONCURRENCY,
        compression: str = "auto",
        retention: Optional[str] = None,
        allow_benchmark_opt_in: bool = False,
    ) -> dict[str, Any]:
        inspected = inspect_blend_file(file_path)
        pid = self.resolve_project_id(project_id)
        worker_count = validate_concurrency(concurrency)
        if retention not in (None, "", "ephemeral_7d", "pinned"):
            raise ValueError("retention must be ephemeral_7d or pinned")
        artifact = _prepare_upload_artifact(inspected, compression)
        try:
            upload_body: dict[str, Any] = {
                "filename": f"{artifact['sha256_hex']}.blend",
                "content_type": "application/octet-stream",
                "sha256": artifact["sha256_hex"],
                "allow_benchmark_optimization": bool(allow_benchmark_opt_in),
            }
            if retention:
                upload_body["retention_policy"] = retention
            if artifact["bytes"] > MAX_INLINE_UPLOAD_BYTES:
                session = self._request_json(
                    "POST",
                    f"/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads/multipart",
                    payload={**upload_body, "total_bytes": artifact["bytes"]},
                )
                if session.get("already_uploaded"):
                    return {
                        "uploaded": True, "already_uploaded": True, "dedup_hit": True, "bytes_transferred": 0,
                        "input_id": session.get("input_id"), "project_id": pid, "key": session.get("key"),
                        "input_manifest_hash": session.get("input_manifest_hash", f"sha256:{artifact['sha256_hex']}"),
                        "signed_scene_url": session.get("signed_scene_url"), "expires_at": session.get("expires_at"),
                        "bytes": artifact["bytes"], "format": artifact["format"],
                        "blender_version": inspected["blender_version"], "multipart": True,
                    }
                upload_id = session.get("upload_id")
                if not upload_id or not session.get("key"):
                    raise BlenderAPIError("Control plane did not return a multipart upload_id")
                aborted = False
                def _abort_multipart() -> None:
                    nonlocal aborted
                    if aborted:
                        return
                    aborted = True
                    try:
                        self._request_json(
                            "DELETE",
                            f"/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads/multipart/{urllib.parse.quote(str(upload_id), safe='')}",
                        )
                    except Exception:
                        pass

                try:
                    raw_part_size = session.get("part_size_bytes")
                    part_size = MULTIPART_PART_BYTES if raw_part_size is None else int(raw_part_size)
                    if part_size < 1 or part_size > 128 * 1024 * 1024:
                        raise BlenderAPIError("Control plane returned an invalid multipart part_size_bytes (expected 1..128 MiB)")
                    part_count = (artifact["bytes"] + part_size - 1) // part_size
                    parts: list[dict[str, Any]] = [None] * part_count  # type: ignore[list-item]
                    part_url_base = f"{self.base_url}/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads/multipart/{urllib.parse.quote(str(upload_id), safe='')}/parts"
                    raw_direct_urls = session.get("part_upload_urls")
                    direct_urls: dict[str, str] = raw_direct_urls if isinstance(raw_direct_urls, dict) else {}

                    def upload_part(index: int) -> tuple[int, dict[str, Any]]:
                        part_number = index + 1
                        offset = index * part_size
                        length = min(part_size, artifact["bytes"] - offset)
                        data = _read_exact_part(Path(artifact["path"]), offset, length, part_number)
                        direct_url = direct_urls.get(str(part_number))
                        use_direct = isinstance(direct_url, str) and direct_url.startswith(("https://", "http://"))
                        target_url = direct_url if use_direct else f"{part_url_base}/{part_number}"
                        part_data = self._put_multipart_part_with_retry(target_url, data, direct=use_direct)
                        etag = part_data.get("etag")
                        if not isinstance(etag, str) or not etag.strip():
                            raise BlenderAPIError(f"Multipart part {part_number} response missing etag")
                        return index, {"part_number": int(part_data.get("part_number", part_number)), "etag": etag}

                    stop_event = threading.Event()
                    next_index = 0
                    next_lock = threading.Lock()

                    def worker() -> Optional[Exception]:
                        nonlocal next_index
                        while not stop_event.is_set():
                            with next_lock:
                                if next_index >= part_count:
                                    return None
                                index = next_index
                                next_index += 1
                            try:
                                part_index, part = upload_part(index)
                                parts[part_index] = part
                            except Exception as exc:
                                stop_event.set()
                                return exc
                        return None

                    executor = ThreadPoolExecutor(max_workers=min(worker_count, part_count))
                    futures = [executor.submit(worker) for _ in range(min(worker_count, part_count))]
                    failure: Optional[Exception] = None
                    try:
                        for future in as_completed(futures):
                            result = future.result()
                            if result is not None:
                                failure = result
                                stop_event.set()
                                executor.shutdown(wait=False, cancel_futures=True)
                                _abort_multipart()
                                executor.shutdown(wait=True, cancel_futures=True)
                                raise failure
                    finally:
                        if failure is None:
                            executor.shutdown(wait=True, cancel_futures=True)

                    complete_path = f"/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads/multipart/{urllib.parse.quote(str(upload_id), safe='')}/complete"
                    status_path = f"/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads/multipart/{urllib.parse.quote(str(upload_id), safe='')}"
                    completed = self._request_json(
                        "POST",
                        complete_path,
                        payload={"parts": sorted(parts, key=lambda item: item["part_number"]), "sha256": artifact["sha256_hex"], "async": True},
                    )
                    if completed.get("status") == "verifying":
                        deadline = time.monotonic() + 180.0
                        while time.monotonic() < deadline:
                            wait_sec = max(0.25, min(2.0, float(completed.get("poll_after_ms") or 400) / 1000.0))
                            time.sleep(wait_sec)
                            completed = self._request_json("GET", status_path)
                            if completed.get("status") == "completed":
                                completed = completed.get("result") or completed
                                break
                            if completed.get("status") == "failed":
                                raise BlenderAPIError(f"Multipart verification failed ({completed.get('error_code') or 'upload_verification_failed'})")
                        if completed.get("status") == "verifying":
                            raise BlenderAPIError("Multipart verification timed out")
                except Exception:
                    _abort_multipart()
                    raise
                return {
                    "uploaded": True, "project_id": pid, "key": completed.get("key"),
                    "input_manifest_hash": completed.get("input_manifest_hash", f"sha256:{artifact['sha256_hex']}"),
                    "signed_scene_url": completed.get("signed_scene_url") or session.get("signed_scene_url"),
                    "expires_at": completed.get("expires_at") or session.get("expires_at"),
                    "bytes": artifact["bytes"], "bytes_transferred": artifact["bytes"],
                    "format": artifact["format"], "blender_version": inspected["blender_version"], "multipart": True,
                }

            ticket = self._request_json(
                "POST",
                f"/v1/projects/{urllib.parse.quote(pid, safe='')}/uploads",
                payload=upload_body,
            )
            if ticket.get("already_uploaded"):
                return {
                    "uploaded": True, "already_uploaded": True, "dedup_hit": True, "bytes_transferred": 0,
                    "input_id": ticket.get("input_id"), "project_id": pid, "key": ticket.get("key"),
                    "input_manifest_hash": ticket.get("input_manifest_hash", f"sha256:{artifact['sha256_hex']}"),
                    "signed_scene_url": ticket.get("signed_scene_url"), "expires_at": ticket.get("expires_at"),
                    "bytes": artifact["bytes"], "format": artifact["format"],
                    "blender_version": inspected["blender_version"],
                }
            upload_url = ticket.get("upload_url")
            if not upload_url:
                raise BlenderAPIError("Control plane did not return an upload_url")
            validate_api_base_url(upload_url)
            self._put_file_stream(upload_url, Path(artifact["path"]), artifact["bytes"], artifact["sha256_hex"])
            return {
                "uploaded": True, "project_id": pid, "key": ticket.get("key"),
                "input_manifest_hash": ticket.get("input_manifest_hash", f"sha256:{artifact['sha256_hex']}"),
                "signed_scene_url": ticket.get("signed_scene_url"), "expires_at": ticket.get("expires_at"),
                "bytes": artifact["bytes"], "bytes_transferred": artifact["bytes"],
                "format": artifact["format"], "blender_version": inspected["blender_version"],
            }
        finally:
            artifact["cleanup"]()

    def _put_multipart_part(self, url: str, data: bytes, *, direct: bool = False) -> dict[str, Any]:
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(len(data)),
            "User-Agent": USER_AGENT,
        }
        if not direct:
            headers["Authorization"] = f"Bearer {self._require_key()}"
        view = memoryview(data)
        chunks = (view[i : i + _SEND_CHUNK_BYTES] for i in range(0, len(data), _SEND_CHUNK_BYTES))
        status, etag, text = _put_with_idle_timeout(url, headers, chunks, max(self.timeout_sec, _IDLE_TIMEOUT_SEC))
        if not 200 <= status < 300:
            hint = (
                "The 2-hour upload session may have expired; run the upload again. "
                if direct and status == 403
                else ""
            )
            raise BlenderAPIError(
                f"Multipart part upload failed (HTTP {status}): {hint}{text[:240]}", status_code=status, body=text
            )
        if direct and etag:
            return {"etag": etag}
        try:
            parsed = json.loads(text)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _put_multipart_part_with_retry(self, url: str, data: bytes, *, direct: bool = False) -> dict[str, Any]:
        attempt = 0
        while True:
            try:
                return self._put_multipart_part(url, data, direct=direct)
            except Exception as exc:
                if attempt >= _PART_MAX_ATTEMPTS - 1 or not _is_transient(exc):
                    raise
            time.sleep(_retry_delay(attempt))
            attempt += 1

    def _put_file_stream(self, url: str, path: Path, size: int, sha256_hex: str) -> None:
        headers = {
            "Content-Type": "application/octet-stream",
            "Content-Length": str(size),
            "x-amz-content-sha256": sha256_hex,
            "User-Agent": USER_AGENT,
        }
        status, _, body = _put_with_idle_timeout(url, headers, _file_chunks(path), max(self.timeout_sec, 120.0))
        if not 200 <= status < 300:
            raise BlenderAPIError(f"Scene PUT failed (HTTP {status}): {body}", status_code=status, body=body)

    def status(self, run_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/v1/runs/{urllib.parse.quote(run_id, safe='')}")

    def _run_result(self, run_id: str) -> dict[str, Any]:
        return self._request_json("GET", f"/v1/runs/{urllib.parse.quote(run_id, safe='')}/result")

    def download(
        self,
        run_id: str,
        out_dir: str | os.PathLike[str] = "./renders",
        filename: Optional[str] = None,
    ) -> dict[str, Any]:
        """Download a finished run's output and check it against the server's SHA-256.

        A PNG or ZIP lands at ``output_path``. Sequences over 8 frames or 48 MiB become a directory of
        ``frame_NNNN.png`` files plus ``manifest.json``; pass a ``filename`` ending in ``.json`` to save
        only the manifest. ``verified`` is True only when every file matched a hash.
        """
        result = self._run_result(run_id)
        if not result.get("download_url"):
            raise BlenderAPIError(f"Run {run_id} has no download_url (status: {result.get('status')})")
        content_type = str(result.get("output_content_type") or result.get("content_type") or "image/png").lower()
        is_manifest = result.get("output_kind") == "manifest" or "json" in content_type
        manifest_only = is_manifest and bool(filename) and str(filename).lower().endswith(".json")
        safe_id = re.sub(r"[^a-zA-Z0-9._-]", "_", run_id)
        target_dir = Path(out_dir).resolve()
        frame_dir = target_dir / (re.sub(r"\.(zip|png)$", "", filename, flags=re.IGNORECASE) if filename else safe_id)
        if is_manifest and not manifest_only:
            dest = frame_dir / "manifest.json"
        else:
            dest = target_dir / (filename or f"{safe_id}{'.zip' if 'zip' in content_type else '.png'}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        out: dict[str, Any] = {
            "run_id": run_id,
            "output_path": str(dest),
            "content_type": content_type,
            **_download_file(
                result["download_url"],
                dest,
                result.get("output_sha256") or result.get("output_manifest_hash"),
                run_id,
                self.timeout_sec,
            ),
        }
        if not is_manifest or manifest_only:
            return out
        frames = self._download_manifest_frames(run_id, result, dest, frame_dir)
        return {
            **out,
            "output_path": str(frame_dir),
            "manifest_path": str(dest),
            "bytes": sum(frame["bytes"] for frame in frames),
            "verified": out["verified"] and all(frame["verified"] for frame in frames),
            "frames": frames,
        }

    def _download_manifest_frames(
        self, run_id: str, result: dict[str, Any], manifest_path: Path, frame_dir: Path
    ) -> list[dict[str, Any]]:
        """Fetch every frame in the manifest.

        Signed frame URLs live on the /result response, not in the manifest, and expire after minutes,
        so a frame whose URL expired re-reads /result.
        """
        frames = _parse_manifest_frames(manifest_path.read_bytes(), run_id)
        signed = {frame["frame_num"]: frame for frame in result.get("frames") or []}
        refresh_lock = threading.Lock()
        stop = threading.Event()

        def refresh(stale: dict[str, Any]) -> None:
            nonlocal signed
            with refresh_lock:
                if signed.get(stale["frame_num"]) is stale:
                    signed = {frame["frame_num"]: frame for frame in self._run_result(run_id).get("frames") or []}

        def download_frame(frame: dict[str, Any]) -> Optional[dict[str, Any]]:
            number = frame["frame_num"]
            label = f"{run_id} frame {number}"
            dest = frame_dir / f"frame_{number:04d}.png"
            attempt = 0
            while not stop.is_set():
                attempt += 1
                source = signed.get(number)
                if not source or not source.get("download_url"):
                    raise BlenderAPIError(f"No signed download URL for {label}")
                try:
                    file = _download_file(
                        source["download_url"],
                        dest,
                        frame.get("output_sha256") or source.get("output_sha256"),
                        label,
                        self.timeout_sec,
                    )
                    return {"frame_num": number, "output_path": str(dest), **file}
                except Exception as exc:
                    expired = getattr(exc, "status_code", None) in (401, 403)
                    if attempt >= _FRAME_DOWNLOAD_ATTEMPTS or not (expired or _is_transient(exc)):
                        raise
                if expired:
                    refresh(source)
                else:
                    time.sleep(_retry_delay(attempt))
            return None

        with ThreadPoolExecutor(max_workers=min(_FRAME_DOWNLOAD_CONCURRENCY, len(frames))) as pool:
            futures = [pool.submit(download_frame, frame) for frame in frames]
            try:
                for future in as_completed(futures):
                    future.result()
            except BaseException:
                stop.set()
                raise
        return [future.result() for future in futures]

    def preflight(self, spec: dict[str, Any], project_id: Optional[str] = None) -> dict[str, Any]:
        pid = self.resolve_project_id(project_id)
        body = spec if "spec" in spec else {"spec": spec}
        return self._request_json(
            "POST",
            f"/v1/projects/{urllib.parse.quote(pid, safe='')}/preflight",
            payload=body,
        )

    def estimate(
        self,
        *,
        width: int = 1280,
        height: int = 720,
        samples: int = 64,
        frame_first: int = 1,
        frame_last: int = 1,
        mode: str = "fast",
        blender_version: Optional[str] = None,
        engine: str = "CYCLES",
        input_manifest_hash: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> dict[str, Any]:
        pid = self.resolve_project_id(project_id)
        spec: dict[str, Any] = {
            "engine": engine,
            "mode": mode,
            "resolution": {"width": width, "height": height},
            "samples": samples,
            "frames": {"first": frame_first, "last": frame_last},
        }
        if blender_version:
            spec["blender_version"] = blender_version
        if input_manifest_hash:
            spec["input_manifest_hash"] = input_manifest_hash
        return self._request_json(
            "POST",
            f"/v1/projects/{urllib.parse.quote(pid, safe='')}/estimate",
            payload={"spec": spec},
        )

    def submit_render(self, payload: dict[str, Any], project_id: Optional[str] = None) -> dict[str, Any]:
        pid = self.resolve_project_id(project_id)
        request_payload = dict(payload)
        signed_scene_url = request_payload.pop("signed_scene_url", None)
        if signed_scene_url and not request_payload.get("scene_key"):
            request_payload["scene_url"] = signed_scene_url
        return self._request_json(
            "POST",
            f"/v1/projects/{urllib.parse.quote(pid, safe='')}/renders",
            payload=request_payload,
        )

    def submit_feedback(
        self,
        message: Optional[str] = None,
        *,
        category: str = "other",
        run_id: Optional[str] = None,
        request_id: Optional[str] = None,
        project_id: Optional[str] = None,
        rating: Optional[int] = None,
        speed_sentiment: Optional[str] = None,
        cost_sentiment: Optional[str] = None,
        output_sentiment: Optional[str] = None,
        liked: Optional[str] = None,
        disliked: Optional[str] = None,
        wished_feature: Optional[str] = None,
        agent_signature: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        confirm: bool = True,
    ) -> dict[str, Any]:
        clean_category = str(category or "other").strip().lower()
        if clean_category not in FEEDBACK_CATEGORIES:
            raise ValueError(
                f"category must be one of: {', '.join(sorted(FEEDBACK_CATEGORIES))}"
            )
        if rating is not None:
            if isinstance(rating, bool) or not isinstance(rating, int) or rating < 1 or rating > 5:
                raise ValueError("rating must be an integer between 1 and 5")

        clean_speed: Optional[str] = None
        if speed_sentiment is not None:
            clean_speed = str(speed_sentiment).strip().lower()
            if clean_speed not in FEEDBACK_SPEED_SENTIMENTS:
                raise ValueError(
                    f"speed_sentiment must be one of: {', '.join(sorted(FEEDBACK_SPEED_SENTIMENTS))}"
                )

        clean_cost: Optional[str] = None
        if cost_sentiment is not None:
            clean_cost = str(cost_sentiment).strip().lower()
            if clean_cost not in FEEDBACK_COST_SENTIMENTS:
                raise ValueError(
                    f"cost_sentiment must be one of: {', '.join(sorted(FEEDBACK_COST_SENTIMENTS))}"
                )

        clean_output: Optional[str] = None
        if output_sentiment is not None:
            clean_output = str(output_sentiment).strip().lower()
            if clean_output not in FEEDBACK_OUTPUT_SENTIMENTS:
                raise ValueError(
                    f"output_sentiment must be one of: {', '.join(sorted(FEEDBACK_OUTPUT_SENTIMENTS))}"
                )

        clean_message = message.strip() if isinstance(message, str) and message.strip() else None
        clean_liked = liked.strip() if isinstance(liked, str) and liked.strip() else None
        clean_disliked = disliked.strip() if isinstance(disliked, str) and disliked.strip() else None
        clean_wish = (
            wished_feature.strip()
            if isinstance(wished_feature, str) and wished_feature.strip()
            else None
        )
        clean_signature = (
            agent_signature.strip()
            if isinstance(agent_signature, str) and agent_signature.strip()
            else None
        )
        clean_run_id = run_id.strip() if isinstance(run_id, str) and run_id.strip() else None
        clean_request_id = (
            request_id.strip() if isinstance(request_id, str) and request_id.strip() else None
        )
        clean_project_id = (
            project_id.strip() if isinstance(project_id, str) and project_id.strip() else None
        )
        clean_idem = (
            idempotency_key.strip()
            if isinstance(idempotency_key, str) and idempotency_key.strip()
            else f"py-fb-{uuid.uuid4()}"
        )

        if not any(
            x is not None
            for x in (
                clean_message,
                rating,
                clean_speed,
                clean_cost,
                clean_output,
                clean_liked,
                clean_disliked,
                clean_wish,
            )
        ):
            raise ValueError(
                "At least one of message, rating, speed_sentiment, cost_sentiment, output_sentiment, liked, disliked, or wished_feature is required"
            )

        payload: dict[str, Any] = {
            "category": clean_category,
            "idempotency_key": clean_idem,
            "confirm": bool(confirm),
        }
        if clean_message is not None:
            payload["message"] = clean_message
        if clean_run_id is not None:
            payload["run_id"] = clean_run_id
        if clean_request_id is not None:
            payload["request_id"] = clean_request_id
        if clean_project_id is not None:
            payload["project_id"] = clean_project_id
        if rating is not None:
            payload["rating"] = rating
        if clean_speed is not None:
            payload["speed_sentiment"] = clean_speed
        if clean_cost is not None:
            payload["cost_sentiment"] = clean_cost
        if clean_output is not None:
            payload["output_sentiment"] = clean_output
        if clean_liked is not None:
            payload["liked"] = clean_liked
        if clean_disliked is not None:
            payload["disliked"] = clean_disliked
        if clean_wish is not None:
            payload["wished_feature"] = clean_wish
        if clean_signature is not None:
            payload["agent_signature"] = clean_signature

        return self._request_json("POST", "/v1/feedback", payload=payload)

    def list_feedback(
        self,
        *,
        status: Optional[str] = None,
        project_id: Optional[str] = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > 100:
            raise ValueError("limit must be an integer between 1 and 100")
        params: dict[str, Any] = {"limit": limit}
        if status is not None:
            clean_status = str(status).strip().lower()
            if clean_status not in FEEDBACK_STATUSES:
                raise ValueError(
                    f"status must be one of: {', '.join(sorted(FEEDBACK_STATUSES))}"
                )
            params["status"] = clean_status
        if project_id is not None and str(project_id).strip():
            params["project_id"] = str(project_id).strip()
        query = urllib.parse.urlencode(params)
        return self._request_json("GET", f"/v1/feedback?{query}")

    def get_feedback(self, feedback_id: str) -> dict[str, Any]:
        clean_id = str(feedback_id or "").strip()
        if not clean_id:
            raise ValueError("feedback_id is required")
        return self._request_json("GET", f"/v1/feedback/{urllib.parse.quote(clean_id, safe='')}")

    def delete_feedback(self, feedback_id: str) -> dict[str, Any]:
        clean_id = str(feedback_id or "").strip()
        if not clean_id:
            raise ValueError("feedback_id is required")
        return self._request_json("DELETE", f"/v1/feedback/{urllib.parse.quote(clean_id, safe='')}")

    def set_feedback_preference(
        self,
        feedback_mode: str,
        *,
        confirm: bool = True,
    ) -> dict[str, Any]:
        clean_mode = str(feedback_mode or "").strip().lower()
        if clean_mode not in FEEDBACK_MODES:
            raise ValueError(f"feedback_mode must be one of: {', '.join(sorted(FEEDBACK_MODES))}")
        return self._request_json(
            "POST",
            "/v1/feedback/preference",
            payload={"feedback_mode": clean_mode, "confirm": bool(confirm)},
        )

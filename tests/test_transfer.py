from __future__ import annotations

import contextlib
import errno
import gzip
import hashlib
import http.server
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterator, Optional
from unittest import mock

from blenderapi import BlenderAPIClient, BlenderAPIError, inspect_blend_file
from blenderapi.client import MAX_INLINE_UPLOAD_BYTES

MIB = 1024 * 1024
PART = os.urandom(8 * MIB)
REAL_ZSTD_BLEND = Path(__file__).parent / "fixtures" / "blender-5.1-zstd-first-frame.blend"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def sha(data: bytes) -> str:
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def frame_png(n: int) -> bytes:
    return PNG_MAGIC + bytes([n]) * (100_000 + n)


class QuietServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def handle_error(self, request: Any, client_address: Any) -> None:
        return


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def reply(self, status: int, body: bytes = b"", **headers: str) -> None:
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, payload: Any) -> None:
        self.reply(200, json.dumps(payload).encode(), Content_Type="application/json")

    def read_body(self, on_mib: Optional[Callable[[], None]] = None) -> bytes:
        remaining = int(self.headers["Content-Length"])
        data = bytearray()
        while remaining:
            chunk = self.rfile.read(min(MIB, remaining))
            if not chunk:
                break
            data += chunk
            remaining -= len(chunk)
            if on_mib:
                on_mib()
        return bytes(data)

    def reset(self) -> None:
        self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        self.close_connection = True
        self.connection.close()


@contextlib.contextmanager
def serve(**methods: Callable[[Handler], None]) -> Iterator[str]:
    server = QuietServer(("127.0.0.1", 0), type("H", (Handler,), methods))
    threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


class BlendVersionTests(unittest.TestCase):
    def test_versions_across_compression_formats(self) -> None:
        cases = [
            ("4.3.2", b"BLENDER-v403REND", "4.3"),
            ("4.5.9", b"BLENDER-v405REND", "4.5"),
            ("5.0.1", b"BLENDER17-01v0500GLOB", "5.0"),
            ("5.1", b"BLENDER17-01v0501REND", "5.1"),
            ("5.2", b"BLENDER17-01v0502REND", "5.2"),
            ("5.3", b"BLENDER17-01v0503GLOB", "5.3"),
            ("5.10", b"BLENDER17-01v0510REND", "5.10"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.blend"
            for release, header, expected in cases:
                raw = header + b"\x07" * 256
                variants = {"raw": raw, "gzip": gzip.compress(raw)}
                if shutil.which("zstd"):
                    variants["zstd"] = subprocess.run(["zstd", "-q", "-c"], input=raw, stdout=subprocess.PIPE, check=True).stdout
                for fmt, data in variants.items():
                    with self.subTest(release=release, fmt=fmt):
                        path.write_bytes(data)
                        info = inspect_blend_file(path)
                        self.assertEqual((info["format"], info["blender_version"]), (fmt, expected))

    @unittest.skipUnless(shutil.which("zstd"), "zstd binary required")
    def test_first_zstd_frame_of_a_scene_saved_by_blender_5_1(self) -> None:
        info = inspect_blend_file(REAL_ZSTD_BLEND)
        self.assertEqual((info["format"], info["blender_version"]), ("zstd", "5.1"))


class PartUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        for name, value in {"_IDLE_TIMEOUT_SEC": 0.6, "_RETRY_BASE_SEC": 0.001}.items():
            patcher = mock.patch(f"blenderapi.client.{name}", value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def put(self, base: str, data: bytes = PART, direct: bool = True) -> dict[str, Any]:
        client = BlenderAPIClient(api_key="bapi_secret", base_url=base, timeout_sec=0.1)
        return client._put_multipart_part_with_retry(f"{base}/part?sig=x", data, direct=direct)

    def test_slow_steady_uplink_completes_five_of_five_with_exact_framing(self) -> None:
        # TCP windows can reopen several MiB at a time, so pace well under idle-timeout-per-window.
        data = PART * 3
        seen: list[tuple[Any, bytes]] = []

        def do_PUT(h: Handler) -> None:
            seen.append((h.headers, h.read_body(lambda: time.sleep(0.06))))
            h.reply(200, ETag='"slow"')

        with serve(do_PUT=do_PUT) as base, ThreadPoolExecutor(5) as pool:
            started = time.monotonic()
            results = list(pool.map(lambda _: self.put(base, data), range(5)))
            self.assertGreater(time.monotonic() - started, 1.2, "must outlast the idle timeout overall")
        self.assertEqual(results, [{"etag": '"slow"'}] * 5)
        self.assertEqual(len(seen), 5, "no attempt may be aborted and retried")
        for headers, body in seen:
            self.assertEqual(headers["Content-Length"], str(len(data)))
            self.assertIsNone(headers["Transfer-Encoding"])
            self.assertIsNone(headers["Authorization"])
            self.assertTrue(body == data, "server must receive the exact bytes")

    def test_stalled_connection_times_out_and_the_part_is_retried(self) -> None:
        attempts: list[int] = []
        release = threading.Event()

        def do_PUT(h: Handler) -> None:
            attempts.append(1)
            if len(attempts) == 1:
                release.wait(10)
                return
            self.assertTrue(h.read_body() == PART, "the retry must resend the exact bytes")
            h.reply(200, ETag='"retried"')

        with serve(do_PUT=do_PUT) as base:
            try:
                self.assertEqual(self.put(base), {"etag": '"retried"'})
            finally:
                release.set()
        self.assertEqual(len(attempts), 2)

    def test_resets_429_and_5xx_retry_up_to_nine_attempts(self) -> None:
        attempts: list[int] = []

        def do_PUT(h: Handler) -> None:
            attempts.append(1)
            n = len(attempts)
            if n <= 2:
                h.rfile.read(1)
                return h.reset()
            self.assertTrue(h.read_body() == PART, "the retry must resend the exact bytes")
            if n < 9:
                return h.reply(503 if n % 2 else 429, b"busy")
            h.reply(200, ETag='"ninth"')

        with serve(do_PUT=do_PUT) as base:
            self.assertEqual(self.put(base), {"etag": '"ninth"'})
        self.assertEqual(len(attempts), 9)

    def test_persistent_5xx_gives_up_after_nine_attempts(self) -> None:
        attempts: list[int] = []

        def do_PUT(h: Handler) -> None:
            attempts.append(1)
            h.read_body()
            h.reply(503, b"busy")

        with serve(do_PUT=do_PUT) as base, self.assertRaises(BlenderAPIError) as caught:
            self.put(base)
        self.assertEqual(caught.exception.status_code, 503)
        self.assertEqual(len(attempts), 9)

    def test_low_level_network_errors_are_transient(self) -> None:
        errors = [TimeoutError(), ConnectionResetError(), BrokenPipeError(), OSError(errno.ENETUNREACH, "down")]
        for error in errors:
            with self.subTest(error=type(error).__name__), mock.patch(
                "blenderapi.client._put_with_idle_timeout", side_effect=[error, (200, '"ok"', "")]
            ) as put:
                self.assertEqual(self.put("http://127.0.0.1:1"), {"etag": '"ok"'})
                self.assertEqual(put.call_count, 2)

    def test_403_fails_fast_with_the_expiry_hint(self) -> None:
        seen: list[Optional[str]] = []

        def do_PUT(h: Handler) -> None:
            seen.append(h.headers["Authorization"])
            h.read_body()
            h.reply(403, b"ExpiredRequest")

        with serve(do_PUT=do_PUT) as base:
            with self.assertRaisesRegex(BlenderAPIError, r"HTTP 403.*2-hour upload session may have expired.*ExpiredRequest"):
                self.put(base)
            self.assertEqual(seen, [None])
            with self.assertRaises(BlenderAPIError) as caught:
                self.put(base, direct=False)
            self.assertNotIn("2-hour", str(caught.exception))
            self.assertEqual(seen, [None, "Bearer bapi_secret"])

    def test_403_sent_before_the_body_is_read_still_fails_fast(self) -> None:
        attempts: list[int] = []
        release = threading.Event()

        def do_PUT(h: Handler) -> None:
            attempts.append(1)
            h.reply(403, b"ExpiredRequest")
            release.wait(10)

        with serve(do_PUT=do_PUT) as base:
            try:
                with self.assertRaisesRegex(BlenderAPIError, "HTTP 403.*2-hour"):
                    self.put(base, PART * 4)
            finally:
                release.set()
        self.assertEqual(len(attempts), 1)

    def test_upload_scene_survives_dropped_connections_without_leaking_the_key(self) -> None:
        part_size = 16 * MIB
        scene = b"BLENDER-v405" + b"\x05" * (MAX_INLINE_UPLOAD_BYTES + 1024 - 12)
        lock = threading.Lock()
        state: dict[str, Any] = {"parts": {}, "drops": 0, "aborts": 0, "auth": []}

        def do_POST(h: Handler) -> None:
            h.read_body()
            if h.path.endswith("/complete"):
                return h.reply_json({"key": "k"})
            base = f"http://{h.headers['Host']}"
            urls = {str(n): f"{base}/direct/{n}" for n in range(1, 5)}
            h.reply_json({"upload_id": "u", "key": "k", "part_size_bytes": part_size, "part_upload_urls": urls})

        def do_PUT(h: Handler) -> None:
            with lock:
                state["auth"].append(h.headers["Authorization"])
                drop = state["drops"] < 6
                state["drops"] += drop
            if drop:
                h.rfile.read(1)
                return h.reset()
            number = int(h.path.rsplit("/", 1)[-1])
            state["parts"][number] = h.read_body()
            h.reply(200, ETag=f'"p{number}"')

        def do_DELETE(h: Handler) -> None:
            state["aborts"] += 1
            h.reply_json({})

        with tempfile.TemporaryDirectory() as tmp, serve(do_POST=do_POST, do_PUT=do_PUT, do_DELETE=do_DELETE) as base:
            path = Path(tmp) / "scene.blend"
            path.write_bytes(scene)
            client = BlenderAPIClient(api_key="bapi_secret", base_url=base)
            self.assertTrue(client.upload_scene(path, project_id="proj", compression="none")["uploaded"])
        self.assertEqual(state["aborts"], 0)
        self.assertEqual(b"".join(state["parts"][n] for n in range(1, 5)), scene)
        self.assertEqual(set(state["auth"]), {None})


class DownloadTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch("blenderapi.client._RETRY_BASE_SEC", 0.001)
        patcher.start()
        self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    @contextlib.contextmanager
    def run_output(
        self,
        content_type: Optional[str],
        body: Optional[bytes] = None,
        *,
        digest: Optional[str] = "auto",
        frames: int = 0,
        manifest: Any = None,
        frame_hash: bool = True,
        on_frame: Optional[Callable[[Handler, int, int, int], bool]] = None,
    ) -> Iterator[tuple[BlenderAPIClient, bytes, dict[str, Any]]]:
        """Serve /result and signed asset URLs in the shape the control plane returns them."""
        numbers = range(1, frames + 1)
        frame_sha = lambda n: sha(frame_png(n)) if frame_hash else None  # noqa: E731
        if manifest is None:
            manifest = {"frames": [{"frame_num": n, "output_r2_key": f"k/{n}", "output_sha256": frame_sha(n)} for n in numbers]}
        payload = body if body is not None else json.dumps(manifest).encode()
        digest = sha(payload) if digest == "auto" else digest
        state: dict[str, Any] = {"results": 0, "frame_calls": 0, "auth": set()}
        lock = threading.Lock()

        def do_GET(h: Handler) -> None:
            base = f"http://{h.headers['Host']}"
            if h.path == "/v1/runs/run_1/result":
                with lock:
                    state["results"] += 1
                    gen = state["results"]
                result: dict[str, Any] = {
                    "status": "succeeded",
                    "verified": True,
                    "output_sha256": digest,
                    "output_content_type": content_type,
                    "download_url": f"{base}/asset/output",
                }
                if frames:
                    result["frames"] = [
                        {"frame_num": n, "output_sha256": frame_sha(n), "download_url": f"{base}/asset/{gen}/{n}"}
                        for n in numbers
                    ]
                return h.reply_json(result)
            state["auth"].add(h.headers["Authorization"])
            if h.path == "/asset/output":
                return h.reply(200, payload, Content_Type=content_type or "application/json")
            _, _, gen_text, number = h.path.split("/")
            with lock:
                state["frame_calls"] += 1
                call = state["frame_calls"]
            if on_frame and on_frame(h, int(number), int(gen_text), call):
                return
            h.reply(200, frame_png(int(number)), Content_Type="image/png")

        with serve(do_GET=do_GET) as base:
            yield BlenderAPIClient(api_key="bapi_secret", base_url=base), payload, state

    def test_png_and_zip_outputs_are_verified(self) -> None:
        for content_type, ext in (("image/png", "png"), ("application/zip", "zip")):
            with self.subTest(ext=ext), self.run_output(content_type, frame_png(1)) as (client, payload, state):
                out = client.download("run_1", self.dir)
                path = self.dir / f"run_1.{ext}"
                self.assertEqual(
                    out,
                    {
                        "run_id": "run_1",
                        "output_path": str(path),
                        "content_type": content_type,
                        "bytes": len(payload),
                        "sha256": sha(payload),
                        "verified": True,
                    },
                )
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(state["auth"], {None}, "the API key must not reach signed URLs")

    def test_corrupted_output_is_rejected_and_leaves_no_file(self) -> None:
        with self.run_output("image/png", frame_png(1), digest=sha(b"other")) as (client, _, _):
            with self.assertRaisesRegex(BlenderAPIError, "SHA-256 verification failed for run_1"):
                client.download("run_1", self.dir)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_missing_hash_reports_unverified_and_still_exposes_sha256(self) -> None:
        with self.run_output("image/png", frame_png(1), digest=None) as (client, payload, _):
            out = client.download("run_1", self.dir)
        self.assertIs(out["verified"], False)
        self.assertEqual(out["sha256"], sha(payload))

    def test_json_body_is_never_written_to_an_image_path(self) -> None:
        with self.run_output(None, b"{}", digest=None) as (client, _, _):
            with self.assertRaisesRegex(BlenderAPIError, "returned JSON"):
                client.download("run_1", self.dir)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_sixty_frame_manifest_downloads_and_verifies_every_png(self) -> None:
        with self.run_output("application/json", frames=60) as (client, payload, state):
            out = client.download("run_1", self.dir, filename="chunk_01.zip")
        frame_dir = self.dir / "chunk_01"
        self.assertEqual(out["output_path"], str(frame_dir))
        self.assertIs(out["verified"], True)
        self.assertEqual(out["sha256"], sha(payload))
        self.assertEqual([f["frame_num"] for f in out["frames"]], list(range(1, 61)))
        for frame in out["frames"]:
            self.assertEqual(Path(frame["output_path"]).read_bytes(), frame_png(frame["frame_num"]))
        self.assertEqual(Path(out["manifest_path"]).read_bytes(), payload)
        self.assertEqual([p.name for p in self.dir.iterdir()], ["chunk_01"])
        self.assertEqual(len(list(frame_dir.iterdir())), 61)
        self.assertEqual(state["auth"], {None})

    def test_json_filename_saves_only_the_manifest(self) -> None:
        with self.run_output("application/json", frames=9) as (client, payload, state):
            out = client.download("run_1", self.dir, filename="run.json")
        self.assertEqual(Path(out["output_path"]).read_bytes(), payload)
        self.assertIs(out["verified"], True)
        self.assertEqual(state["frame_calls"], 0)

    def test_corrupted_manifest_frame_is_rejected_and_never_written(self) -> None:
        def corrupt(h: Handler, n: int, _gen: int, _call: int) -> bool:
            if n == 7:
                h.reply(200, b"corrupted", Content_Type="image/png")
            return n == 7

        with self.run_output("application/json", frames=9, on_frame=corrupt) as (client, _, state):
            with self.assertRaisesRegex(BlenderAPIError, "SHA-256 verification failed for run_1 frame 7"):
                client.download("run_1", self.dir)
        names = [p.name for p in (self.dir / "run_1").iterdir()]
        self.assertFalse([n for n in names if "0007" in n or ".tmp-" in n])
        self.assertLessEqual(state["frame_calls"], 9)

    def test_frames_without_hashes_report_unverified(self) -> None:
        with self.run_output("application/json", frames=9, frame_hash=False) as (client, _, _):
            out = client.download("run_1", self.dir)
        self.assertIs(out["verified"], False)
        self.assertFalse(any(frame["verified"] for frame in out["frames"]))

    def test_expired_frame_urls_refresh_and_truncated_bodies_retry(self) -> None:
        def flaky(h: Handler, n: int, gen: int, call: int) -> bool:
            if gen == 1 and call > 4:
                h.reply(403, b"signed_url_invalid")
                return True
            if call == 2:
                h.send_response(200)
                h.send_header("Content-Length", "100002")
                h.end_headers()
                h.wfile.write(b"partial")
                h.close_connection = True
                return True
            return False

        with self.run_output("application/json", frames=12, on_frame=flaky) as (client, _, state):
            out = client.download("run_1", self.dir)
        self.assertIs(out["verified"], True)
        self.assertEqual(len(out["frames"]), 12)
        self.assertGreaterEqual(state["results"], 2)

    def test_unusable_manifest_frame_numbers_are_rejected(self) -> None:
        for frames in (None, [], [{"frame_num": "../../x"}], [{"frame_num": True}], [{"frame_num": 1}, {"frame_num": 1}]):
            with self.subTest(frames=frames), self.run_output("application/json", frames=1, manifest={"frames": frames}) as (client, _, _):
                with self.assertRaisesRegex(BlenderAPIError, "no valid frame list"):
                    client.download("run_1", self.dir)


if __name__ == "__main__":
    unittest.main()

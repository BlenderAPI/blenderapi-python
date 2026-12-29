from __future__ import annotations

import http.server
import json
import re
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from blenderapi import BlenderAPIClient, inspect_blend_file, parse_blend_header, validate_api_base_url
from blenderapi.cli import main as cli_main


class BlenderAPIPyTests(unittest.TestCase):
    def test_validate_api_base_url(self) -> None:
        self.assertEqual(validate_api_base_url("https://blenderapi.com/"), "https://blenderapi.com")
        self.assertEqual(validate_api_base_url("http://127.0.0.1:8787/"), "http://127.0.0.1:8787")
        with self.assertRaises(ValueError):
            validate_api_base_url("http://evil.example.com")

    def test_parse_blend_headers(self) -> None:
        self.assertEqual(parse_blend_header(b"BLENDER-v432payload"), ("raw", "4.32"))
        self.assertEqual(parse_blend_header(b"BLENDER17-01v0501payload"), ("raw", "5.1"))
        self.assertEqual(parse_blend_header(b"\x1f\x8b\x08\x00"), ("gzip", None))
        self.assertEqual(parse_blend_header(b"\x28\xb5\x2f\xfd\x00"), ("zstd", None))
        with self.assertRaises(ValueError):
            parse_blend_header(b"NOT_A_BLEND")

    def test_inspect_and_upload_and_estimate(self) -> None:
        captured: dict[str, object] = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                self.assertEqual(self.headers.get("Authorization"), "Bearer bapi_test_py")
                if self.path == "/v1/projects/proj_py/uploads":
                    captured["upload_req"] = body
                    resp = {
                        "key": f"projects/proj_py/inputs/{body['sha256']}.blend",
                        "upload_url": f"http://127.0.0.1:{self.server.server_port}/put-scene",
                    "signed_scene_url": "https://signed.example/scene",
                    "expires_at": "2030-01-01T00:00:00Z",
                    }
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/v1/projects/proj_py/preflight":
                    captured["preflight_req"] = body
                    spec = body.get("spec") if isinstance(body, dict) else None
                    self.assertEqual(isinstance(spec, dict), True)
                    resp = {"ok": True, "accepted": True, "spec": spec}
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                if self.path == "/v1/projects/proj_py/estimate":
                    captured["estimate_req"] = body
                    spec = body.get("spec") if isinstance(body, dict) else None
                    self.assertEqual(isinstance(spec, dict), True)
                    resp = {"id": "qt_py_1", "estimated_cents": 15, "mode": spec["mode"]}
                    raw = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                captured["put_body"] = self.rfile.read(length)
                captured["put_sha"] = self.headers.get("x-amz-content-sha256")
                self.send_response(200)
                self.end_headers()

            def assertEqual(self, a: object, b: object) -> None:
                if a != b:
                    raise AssertionError(f"{a!r} != {b!r}")

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                blend_path = Path(tmp) / "scene.blend"
                payload = b"BLENDER17-01v0501hello-arcmira"
                blend_path.write_bytes(payload)

                info = inspect_blend_file(blend_path)
                self.assertEqual(info["format"], "raw")
                self.assertEqual(info["blender_version"], "5.1")
                self.assertRegex(info["sha256"], r"^sha256:[0-9a-f]{64}$")

                client = BlenderAPIClient(
                    api_key="bapi_test_py",
                    base_url=f"http://127.0.0.1:{server.server_port}",
                )
                up = client.upload_scene(blend_path, project_id="proj_py", compression="none")
                self.assertTrue(up["uploaded"])
                self.assertEqual(up["signed_scene_url"], "https://signed.example/scene")
                self.assertEqual(up["expires_at"], "2030-01-01T00:00:00Z")
                self.assertEqual(captured["put_body"], payload)
                self.assertEqual(up["input_manifest_hash"], f"sha256:{captured['put_sha']}")

                pf = client.preflight(
                    {
                        "blender_version": "5.0.1",
                        "engine": "CYCLES",
                        "mode": "batch",
                        "resolution": {"width": 1920, "height": 1080},
                        "samples": 128,
                        "frames": {"first": 1, "last": 1},
                    },
                    project_id="proj_py",
                )
                self.assertTrue(pf["ok"])
                self.assertIn("spec", captured["preflight_req"])

                quote = client.estimate(
                    width=1920,
                    height=1080,
                    samples=128,
                    mode="batch",
                    blender_version="5.0.1",
                    project_id="proj_py",
                )
                self.assertEqual(quote["mode"], "batch")
                self.assertIn("spec", captured["estimate_req"])
                self.assertEqual(captured["estimate_req"]["spec"]["mode"], "batch")
                self.assertEqual(cli_main(["preflight", str(blend_path)]), 0)
        finally:
            server.shutdown()
            server.server_close()

    def test_zero_external_provider_brand_leaks(self) -> None:
        pkg_root = Path(__file__).resolve().parents[1]
        provider_pattern = re.compile("|".join([
            "".join(["mod", "al"]),
            "".join(["sal", "ad"]),
            "".join(["run", "pod"]),
            "".join(["vast", r"\.ai"]),
        ]), re.IGNORECASE)
        for sample in ["".join(["mod", "al"]), "".join(["sal", "ad"]), "".join(["run", "pod"]), "".join(["vast", ".ai"])]:
            self.assertIsNotNone(provider_pattern.search(sample))
        for rel in [
            "pyproject.toml",
            "README.md",
            ".github/workflows/publish.yml",
            "src/blenderapi/__init__.py",
            "src/blenderapi/client.py",
            "src/blenderapi/cli.py",
        ]:
            text = (pkg_root / rel).read_text(encoding="utf-8")
            self.assertIsNone(provider_pattern.search(text), f"Brand leak in {rel}")
        readme_text = (pkg_root / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("\u2014", readme_text, "Em dash found in README.md")
        cogs_pattern = re.compile(r"\$\d+(?:\.\d+)?\s*(?:compute|direct\s+cost|cogs)|\bdirect_cost(?:_micros|_usd)?\b|\b1k-qvf\b", re.IGNORECASE)
        self.assertIsNotNone(cogs_pattern.search("".join(["$0.", "0025 ", "compute"])))
        for rel in ["pyproject.toml", "README.md"]:
            text = (pkg_root / rel).read_text(encoding="utf-8")
            self.assertIsNone(cogs_pattern.search(text), f"Internal compute cost leak in {rel}")

    def test_multipart_upload_uses_session_part_size_and_aborts_on_failure(self) -> None:
        captured: dict[str, object] = {"parts": [], "aborts": 0}
        part_size = 5 * 1024 * 1024

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _json(self, status: int, payload: dict[str, object]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path.endswith("/uploads/multipart"):
                    captured["init"] = body
                    self._json(200, {"upload_id": "mp_py", "key": "canonical", "part_size_bytes": part_size, "part_count": 11})
                    return
                if self.path.endswith("/complete"):
                    captured["complete"] = body
                    self._json(200, {"key": "canonical", "input_manifest_hash": f"sha256:{body['sha256']}"})
                    return
                self._json(404, {})

            def do_PUT(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                payload = self.rfile.read(length)
                parts = captured["parts"]
                assert isinstance(parts, list)
                parts.append({"bytes": len(payload), "content_length": length, "user_agent": self.headers.get("User-Agent"), "part": int(self.path.rsplit("/", 1)[-1])})
                self._json(200, {"part_number": int(self.path.rsplit("/", 1)[-1]), "etag": f"etag-{self.path.rsplit('/', 1)[-1]}"})

            def do_DELETE(self) -> None:
                captured["aborts"] = int(captured["aborts"]) + 1
                self._json(200, {"aborted": True})

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                blend_path = Path(tmp) / "large.blend"
                payload = bytearray(b"a" * (part_size * 10 + 7))
                payload[:7] = b"BLENDER"
                blend_path.write_bytes(payload)
                client = BlenderAPIClient(api_key="bapi_test_py", base_url=f"http://127.0.0.1:{server.server_port}")
                result = client.upload_scene(blend_path, project_id="proj_py", compression="none")
                self.assertTrue(result["multipart"])
                parts = captured["parts"]
                self.assertEqual([p["bytes"] for p in sorted(parts, key=lambda item: item["part"])], [part_size] * 10 + [7])
                self.assertTrue(all(p["content_length"] == p["bytes"] for p in parts))
                self.assertTrue(all(p["user_agent"] == "blenderapi-py/0.1.0" for p in parts))
                self.assertEqual(len(captured["complete"]["parts"]), 11)
                self.assertEqual(captured["aborts"], 0)
        finally:
            server.shutdown()
            server.server_close()

        fail_state: dict[str, int] = {"aborts": 0}

        class FailingHandler(Handler):
            def do_POST(self) -> None:
                if self.path.endswith("/uploads/multipart"):
                    self._json(200, {"upload_id": "mp_py_fail", "key": "canonical", "part_size_bytes": part_size, "part_count": 11})
                    return
                super().do_POST()

            def do_PUT(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(500)
                self.end_headers()

            def do_DELETE(self) -> None:
                fail_state["aborts"] += 1
                self._json(200, {"aborted": True})

        failing = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FailingHandler)
        thread = threading.Thread(target=failing.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                blend_path = Path(tmp) / "large.blend"
                payload = bytearray(b"a" * (part_size * 10 + 1)); payload[:7] = b"BLENDER"; blend_path.write_bytes(payload)
                client = BlenderAPIClient(api_key="bapi_test_py", base_url=f"http://127.0.0.1:{failing.server_port}")
                with mock.patch("blenderapi.client._RETRY_BASE_SEC", 0.001), self.assertRaises(Exception):
                    client.upload_scene(blend_path, project_id="proj_py", compression="none")
                self.assertEqual(fail_state["aborts"], 1)
        finally:
            failing.shutdown()
            failing.server_close()

    def test_multipart_failure_stops_new_parts_and_retries_dropped_socket(self) -> None:
        state = {"puts": 0, "aborts": 0, "attempts": 0}
        part_size = 3 * 1024 * 1024

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _json(self, status: int, payload: dict[str, object]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0")); self.rfile.read(length)
                self._json(200, {"upload_id": "mp_fast_fail", "key": "canonical", "part_size_bytes": part_size})

            def do_PUT(self) -> None:
                state["puts"] += 1
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self._json(401, {"error": "unauthorized"})

            def do_DELETE(self) -> None:
                state["aborts"] += 1; self._json(200, {"aborted": True})

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "many-parts.blend"
                payload = bytearray(b"a" * (part_size * 20)); payload[:7] = b"BLENDER"; path.write_bytes(payload)
                client = BlenderAPIClient(api_key="bapi_test_py", base_url=f"http://127.0.0.1:{server.server_port}")
                with self.assertRaises(Exception):
                    client.upload_scene(path, project_id="proj_py", compression="none", concurrency=2)
                self.assertLessEqual(state["puts"], 3)
                self.assertEqual(state["aborts"], 1)
        finally:
            server.shutdown(); server.server_close()

        drop_state = {"attempts": 0}

        class DropHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def do_PUT(self) -> None:
                drop_state["attempts"] += 1
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if drop_state["attempts"] == 1:
                    self.connection.close(); return
                raw = b'{"part_number":1,"etag":"retry-ok"}'
                self.send_response(200); self.send_header("Content-Length", str(len(raw))); self.end_headers(); self.wfile.write(raw)

        dropped = http.server.ThreadingHTTPServer(("127.0.0.1", 0), DropHandler)
        threading.Thread(target=dropped.serve_forever, daemon=True).start()
        try:
            client = BlenderAPIClient(api_key="bapi_test_py", base_url=f"http://127.0.0.1:{dropped.server_port}")
            part = client._put_multipart_part_with_retry(f"http://127.0.0.1:{dropped.server_port}/part", b"payload")
            self.assertEqual(part["etag"], "retry-ok")
            self.assertEqual(drop_state["attempts"], 2)
        finally:
            dropped.shutdown(); dropped.server_close()


if __name__ == "__main__":
    unittest.main()

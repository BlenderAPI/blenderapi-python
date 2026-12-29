from __future__ import annotations

import json
import unittest
from typing import Any
from unittest.mock import patch

from blenderapi import BlenderAPIClient


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class BlenderAPIFeedbackSDKTests(unittest.TestCase):
    def _client(self) -> BlenderAPIClient:
        return BlenderAPIClient(api_key="bapi_py_feedback_test", base_url="https://blenderapi.com")

    def test_submit_feedback_sends_expected_path_headers_and_payload(self) -> None:
        captured: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured.append(
                {
                    "method": req.get_method(),
                    "url": req.full_url,
                    "auth": req.get_header("Authorization"),
                    "content_type": req.get_header("Content-type"),
                    "body": json.loads(req.data.decode("utf-8")) if req.data else None,
                }
            )
            return _FakeHTTPResponse(
                {
                    "feedback_id": "fb_py_001",
                    "status": "received",
                    "coaching_tips": ["Use mode='batch' for 40% off 24h SLA renders."],
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = self._client().submit_feedback(
                "Queue warmup felt slow",
                category="slow",
                run_id="run_123",
                request_id="req_456",
                project_id="proj_py",
                rating=4,
                speed_sentiment="slow",
                cost_sentiment="great_value",
                output_sentiment="nailed_it",
                liked="Sharp denoising",
                disliked="Initial queue delay",
                wished_feature="Warm worker indicator",
                agent_signature="python-pipeline/1.0",
                idempotency_key="idem_fb_1",
                confirm=True,
            )

        self.assertEqual(res["feedback_id"], "fb_py_001")
        self.assertEqual(len(captured), 1)
        req = captured[0]
        self.assertEqual(req["method"], "POST")
        self.assertEqual(req["url"], "https://blenderapi.com/v1/feedback")
        self.assertEqual(req["auth"], "Bearer bapi_py_feedback_test")
        self.assertEqual(
            req["body"],
            {
                "category": "slow",
                "idempotency_key": "idem_fb_1",
                "confirm": True,
                "message": "Queue warmup felt slow",
                "run_id": "run_123",
                "request_id": "req_456",
                "project_id": "proj_py",
                "rating": 4,
                "speed_sentiment": "slow",
                "cost_sentiment": "great_value",
                "output_sentiment": "nailed_it",
                "liked": "Sharp denoising",
                "disliked": "Initial queue delay",
                "wished_feature": "Warm worker indicator",
                "agent_signature": "python-pipeline/1.0",
            },
        )

    def test_submit_feedback_generates_idempotency_key_and_validates_inputs(self) -> None:
        captured: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured.append(json.loads(req.data.decode("utf-8")))
            return _FakeHTTPResponse({"feedback_id": "fb_py_002", "status": "received"})

        client = self._client()
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            client.submit_feedback(rating=5, speed_sentiment="fast", confirm=False)

        self.assertEqual(len(captured), 1)
        self.assertTrue(captured[0]["idempotency_key"].startswith("py-fb-"))
        self.assertEqual(captured[0]["confirm"], False)
        self.assertEqual(captured[0]["category"], "other")

        with self.assertRaises(ValueError):
            client.submit_feedback()
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", category="unknown_cat")
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", rating=6)
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", rating=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", speed_sentiment="blazing")
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", cost_sentiment="free")
        with self.assertRaises(ValueError):
            client.submit_feedback("ok", output_sentiment="blurry")

    def test_list_get_delete_and_preference_methods(self) -> None:
        calls: list[dict[str, Any]] = []

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            body = json.loads(req.data.decode("utf-8")) if req.data else None
            calls.append({"method": req.get_method(), "url": req.full_url, "body": body})
            if req.get_method() == "GET" and "/v1/feedback?" in req.full_url:
                return _FakeHTTPResponse({"items": [{"feedback_id": "fb_1", "status": "shipped"}], "total": 1})
            if req.get_method() == "GET" and "/v1/feedback/fb_1" in req.full_url:
                return _FakeHTTPResponse({"feedback_id": "fb_1", "status": "shipped", "public_note": "Done"})
            if req.get_method() == "DELETE":
                return _FakeHTTPResponse({"deleted": True, "feedback_id": "fb_1"})
            if req.get_method() == "POST" and req.full_url.endswith("/v1/feedback/preference"):
                return _FakeHTTPResponse({"feedback_mode": body["feedback_mode"], "updated": True})
            raise AssertionError(f"Unexpected request: {req.get_method()} {req.full_url}")

        client = self._client()
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            listed_default = client.list_feedback()
            listed_filtered = client.list_feedback(status="shipped", project_id="proj_1", limit=5)
            detail = client.get_feedback("fb_1")
            deleted = client.delete_feedback("fb_1")
            pref = client.set_feedback_preference("auto", confirm=True)

        self.assertEqual(listed_default["total"], 1)
        self.assertEqual(listed_filtered["items"][0]["status"], "shipped")
        self.assertEqual(detail["public_note"], "Done")
        self.assertTrue(deleted["deleted"])
        self.assertEqual(pref["feedback_mode"], "auto")

        self.assertEqual(calls[0], {"method": "GET", "url": "https://blenderapi.com/v1/feedback?limit=20", "body": None})
        self.assertEqual(
            calls[1],
            {
                "method": "GET",
                "url": "https://blenderapi.com/v1/feedback?limit=5&status=shipped&project_id=proj_1",
                "body": None,
            },
        )
        self.assertEqual(calls[2], {"method": "GET", "url": "https://blenderapi.com/v1/feedback/fb_1", "body": None})
        self.assertEqual(calls[3], {"method": "DELETE", "url": "https://blenderapi.com/v1/feedback/fb_1", "body": None})
        self.assertEqual(
            calls[4],
            {
                "method": "POST",
                "url": "https://blenderapi.com/v1/feedback/preference",
                "body": {"feedback_mode": "auto", "confirm": True},
            },
        )

        with self.assertRaises(ValueError):
            client.list_feedback(status="invalid")
        with self.assertRaises(ValueError):
            client.list_feedback(limit=0)
        with self.assertRaises(ValueError):
            client.get_feedback("   ")
        with self.assertRaises(ValueError):
            client.delete_feedback("")
        with self.assertRaises(ValueError):
            client.set_feedback_preference("always")


if __name__ == "__main__":
    unittest.main()

"""Command-line entrypoint for the blenderapi Python package."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional, Sequence

from .client import DEFAULT_BASE_URL, BlenderAPIClient, inspect_blend_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blenderapi",
        description="BlenderAPI CLI: local .blend preflight, upload, and Cycles GPU estimates.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("BLENDERAPI_BASE_URL", DEFAULT_BASE_URL),
        help="BlenderAPI base URL (default: https://blenderapi.com)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("BLENDERAPI_API_TOKEN", ""),
        help="BlenderAPI API key (bapi_...)",
    )
    parser.add_argument(
        "--project",
        default=os.environ.get("BLENDERAPI_PROJECT_ID", ""),
        help="Target BlenderAPI project ID",
    )

    sub = parser.add_subparsers(dest="command")

    p_preflight = sub.add_parser("preflight", help="Inspect a local .blend file without executing Blender")
    p_preflight.add_argument("scene", help="Path to local .blend file")

    p_upload = sub.add_parser("upload", help="Upload a local .blend file to BlenderAPI")
    p_upload.add_argument("scene", help="Path to local .blend file")
    p_upload.add_argument("--concurrency", type=int, default=6, help="Multipart workers (1..16)")
    p_upload.add_argument("--compress", choices=["auto", "zstd", "none"], default="auto")
    p_upload.add_argument("--retention", choices=["ephemeral_7d", "pinned"])
    p_upload.add_argument("--allow-benchmark-opt-in", action="store_true")

    p_est = sub.add_parser("estimate", help="Request a realtime or 24h batch render price quote")
    p_est.add_argument("--width", type=int, default=1280)
    p_est.add_argument("--height", type=int, default=720)
    p_est.add_argument("--samples", type=int, default=64)
    p_est.add_argument("--first-frame", type=int, default=1)
    p_est.add_argument("--last-frame", type=int, default=1)
    p_est.add_argument("--mode", choices=["fast", "realtime", "batch"], default="fast")
    p_est.add_argument("--blender-version", default=None)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0

    try:
        if args.command == "preflight":
            out = inspect_blend_file(args.scene)
        elif args.command == "upload":
            client = BlenderAPIClient(api_key=args.token, base_url=args.base_url)
            out = client.upload_scene(
                args.scene,
                project_id=args.project or None,
                concurrency=args.concurrency,
                compression=args.compress,
                retention=args.retention,
                allow_benchmark_opt_in=args.allow_benchmark_opt_in,
            )
        elif args.command == "estimate":
            client = BlenderAPIClient(api_key=args.token, base_url=args.base_url)
            out = client.estimate(
                width=args.width,
                height=args.height,
                samples=args.samples,
                frame_first=args.first_frame,
                frame_last=args.last_frame,
                mode=args.mode,
                blender_version=args.blender_version,
                project_id=args.project or None,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

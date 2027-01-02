![Blender Cycles volumetric render (1920x1080, 128 spp)](https://blenderapi.com/renders/cycles-volumetric-1080p-b5.png)

# blenderapi

Render `.blend` scenes on NVIDIA GPUs, inspect 9 local 3D formats offline (`xray`), and lint Blender Python scripts (`lint`) from Python or CI. Pure Python 3.9+ stdlib, zero third-party dependencies.

```bash
uv pip install blenderapi
# or
pip install blenderapi
```

## Offline X-Ray and Python Lint (No Key Required)

```python
from blenderapi import lint_script, xray

# Inspect .blend, .glb, .gltf, .usda, .usdc, .obj, .fbx, .stl, Node Paste JSON, or textures offline
report = xray("scene.blend")
card = xray("model.glb", support_card=True)

# Check 28 Blender 2.80 through 5.x migrations + 543 translated node lookups
lint = lint_script('bsdf = nodes["Principled BSDF"]\n', fix=True, strict_locale=True)
```

```bash
blenderapi xray scene.blend --json
blenderapi lint render_script.py --strict --fix
```

## Quickstart

```python
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from blenderapi import BlenderAPIClient, inspect_blend_file

client = BlenderAPIClient(api_key=os.environ["BLENDERAPI_API_TOKEN"])

# 1. Local 24-byte header + SHA-256 check (never executes Blender)
meta = inspect_blend_file("scene.blend")
runtime = str(meta.get("blender_version") or "") or None

# 2. Upload once (up to 5 GiB, SHA-256 deduplicated, 16 MiB multipart above 50 MiB)
uploaded = client.upload_scene("scene.blend")

# 3. Free quote and hard spend cap (realtime or 40% off 24h batch)
quote = client.estimate(
    width=3840,
    height=2160,
    samples=128,
    frame_first=1,
    frame_last=1,
    mode="batch",
    blender_version=runtime,
    input_manifest_hash=uploaded["input_manifest_hash"],
)
print(quote["estimated_cents"], quote["max_charge_cents"])

# 4. Submit after confirming quote["max_charge_cents"]
run = client.submit_render(
    {
        "quote_id": quote["id"],
        "idempotency_key": f"shot-{uuid.uuid4()}",
        "budget_cap": {"currency": "USD", "cents": quote["max_charge_cents"]},
        "spec": quote["spec"],
        "scene_key": uploaded["key"],
        "gpu_tier": "auto",
    }
)
print(run["run_id"], run.get("status"))

# Once client.status(run["run_id"])["status"] == "succeeded", download and verify SHA-256.
# Sequences over 8 frames or 48 MiB save as a directory of frame_0001.png files + manifest.json.
saved = client.download(run["run_id"], out_dir="./renders")
print(saved["output_path"], saved["sha256"], saved["verified"])
```

## Parallel fanout

```python
ranges = [(i * 6 + 1, (i + 1) * 6) for i in range(8)]
quotes = [
    client.estimate(
        width=1920,
        height=1080,
        samples=64,
        frame_first=first,
        frame_last=last,
        mode="fast",
        blender_version=runtime,
        input_manifest_hash=uploaded["input_manifest_hash"],
    )
    for first, last in ranges
]
total_cap_cents = sum(q["max_charge_cents"] for q in quotes)
print(f"8 chunks hard cap: ${total_cap_cents / 100:.2f}")


def submit_chunk(q: dict) -> dict:
    return client.submit_render(
        {
            "quote_id": q["id"],
            "idempotency_key": f"burst-{uuid.uuid4()}",
            "budget_cap": {"currency": "USD", "cents": q["max_charge_cents"]},
            "spec": q["spec"],
            "scene_key": uploaded["key"],
            "gpu_tier": "auto",
        }
    )


# Submit after confirming total_cap_cents:
with ThreadPoolExecutor(max_workers=8) as pool:
    runs = list(pool.map(submit_chunk, quotes))
```

Account identity and default project lookup:

```python
me = client.me()
project_id = client.resolve_project_id()
print(me["account"]["email"], project_id)
```

## CLI

Global flags (`--token`, `--base-url`, `--project`) precede the subcommand, or set `BLENDERAPI_API_TOKEN`:

```bash
export BLENDERAPI_API_TOKEN=bapi_YOUR_KEY

blenderapi preflight scene.blend
blenderapi upload scene.blend
blenderapi estimate --width 3840 --height 2160 --samples 128 --first-frame 1 --last-frame 1 --mode batch
```

## Pricing

No seats or monthly subscriptions. Prepaid via Stripe from `$5`.

Estimates are free and bind a `+25%` hard cap for 15 minutes. Final charge is `min(actual, cap)`, unused holds return automatically, and worker failures charge `$0`.

| Spec | Realtime | 24h batch (-40%) |
|---|---:|---:|
| `1920x1080`, 64 spp, 1 frame | `$0.07` | `$0.05` |
| `3840x2160`, 128 spp, 1 frame | `$0.11` | `$0.07` |
| `3840x2160`, 256 spp, 60 frames | `$5.16` | `$3.10` |

Formula: `$0.06` base plus `$0.01` per 250M pixel-samples (`$0.05` batch floor). Quoted per frame and per second at 24 FPS at [blenderapi.com/pricing](https://blenderapi.com/pricing). Live verified receipts: [blenderapi.com/benchmarks](https://blenderapi.com/benchmarks).

## Isolation and limits

`.blend` files are treated as untrusted input.

- `inspect_blend_file` reads the first 24 bytes (raw, gzip, or zstd) and computes SHA-256 locally without installing or launching Blender.
- Cloud workers execute each render in a single-use, network-isolated container (`seccomp-bpf` socket block, non-root `UID 65532`, `--factory-startup`, `--disable-autoexec`, `--python-exit-code 1`).
- Every downloaded PNG, ZIP, or frame manifest is verified against its server SHA-256 on disk. `verified` is `False` when no hash is returned.
- Scope: supported Blender `.blend` files (`CYCLES`, `BLENDER_EEVEE_NEXT`), up to `5 GiB` upload, `3840x2160`, `1..60` frames per run, `1..4096` samples, `210s` single-worker timeout.

Coding agents: `npx blenderapi@latest setup --yes` installs the Node CLI and 5 skills, or connect Remote MCP at `https://blenderapi.com/mcp` (`https://mcp.blenderapi.com`). Reference: [blenderapi.com/compatibility](https://blenderapi.com/compatibility), [blenderapi.com/docs](https://blenderapi.com/docs), [blenderapi.com/llms.txt](https://blenderapi.com/llms.txt).

Arcmira.

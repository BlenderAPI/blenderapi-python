"""In-memory format probes written to a private directory for the public path API."""
import base64
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib

from blenderapi import inspect_universal_3d, lint_script, xray
from blenderapi._zstd import decompress
from blenderapi.cli import main

SCENE = {"asset": {"version": "2.0"}, "materials": [{"name": "PrivatePaint"}]}
MESH = b"\nv 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n"
GRAPH = {"schema": "blenderapi.node_paste.v1", "blender": lint_script("")["target"],
         "tree": "ShaderNodeTree", "title": "PrivatePaint",
         "nodes": [{"key": "secret", "type": "ShaderNodeOutputMaterial", "at": [0, 0]}], "links": []}


def u32(n):
    return struct.pack("<I", n)


def png(width=1, height=1, mode=6, bits=8):
    header = b"IHDR" + struct.pack(">IIBB3x", width, height, bits, mode)
    return (b"\x89PNG\r\n\x1a\n\0\0\0\r" + header + struct.pack(">I", zlib.crc32(header))
            + bytes(4) + b"IDAT")


def exr():
    def attr(key, kind, data):
        return key + b"\0" + kind + b"\0" + u32(len(data)) + data

    channels = b"".join(bytes([name, 0]) + struct.pack("<4I", 1, 0, 1, 1) for name in b"RGB")
    return (b"v/1\x01" + u32(2) + attr(b"dataWindow", b"box2i", bytes(16))
            + attr(b"channels", b"chlist", channels + b"\0") + b"\0")


def blend(active="", wide=True, image=None, path=b""):
    def block(tag, payload=b"", index=0):
        header = (struct.pack("<4sI8xQQ", tag, index, len(payload), 1) if wide
                  else struct.pack("<4sI8xII", tag, len(payload), index, 1))
        return header + payload

    schema = (b"SDNANAME" + u32(0) + b"TYPE" + u32(2) + b"Scene\0ChannelDriver\0TLEN" + u32(0)
              + b"STRC" + u32(2) + u32(0) + u32(1))
    raw = (b"BLENDER17-01v0503" if wide else b"BLENDER-v403") + block(b"SC")
    if image or path:
        raw += block(b"IM", path)
    if image:
        raw += block(b"DATA", image) + block(b"ME") + block(b"DATA", image)
    if active:
        raw += block(b"TX") if active == "text" else block(b"DATA", index=1)
    return raw + block(b"DNA1", schema) + block(b"ENDB")


def stored_zstd(raw):
    return b"\x28\xb5\x2f\xfd\xa0" + u32(len(raw)) + u32(len(raw) * 8 + 1)[:3] + raw


def glb(doc, binary=b""):
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    chunks = u32(len(text)) + b"JSON" + text
    if binary:
        binary += bytes(-len(binary) % 4)
        chunks += u32(len(binary)) + b"BIN\0" + binary
    return b"glTF" + u32(2) + u32(len(chunks) + 12) + chunks


def usdc():
    return (b"PXR-USDC" + bytes(8) + struct.pack("<Q", 88) + bytes(64) + struct.pack("<Q", 4)
            + b"".join(key.ljust(32, b"\0") for key in (b"TOKENS", b"FIELDS", b"PATHS", b"SPECS")))


class XrayTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def file(self, ext, data):
        path = self.root / ("PrivateAsset." + ext)
        path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())
        return path

    def check(self, ext, data, reason=None):
        result = xray(self.file(ext, data))
        self.assertNotRegex(json.dumps(result).lower(), "private|secret|example.invalid")
        self.assertEqual(result.get("reason"), reason, result)
        self.assertEqual(result["render_allowed"], reason is None)
        self.assertEqual(result["risk"] == "high_risk", reason is not None)
        return result

    def test_blend_headers_drivers_and_text(self):
        encoders = [bytes, gzip.compress, stored_zstd]
        try:
            from compression import zstd
        except ImportError:
            pass
        else:
            encoders.append(zstd.compress)
        for encode in encoders:
            for wide in (True, False):
                for active in ("", "driver", "text"):
                    with self.subTest(codec=encode, wide=wide, active=active):
                        self.check("blend", encode(blend(active, wide)), "active_content" if active else None)

    def test_packed_image_ownership_and_paths(self):
        for encode in (bytes, gzip.compress, stored_zstd):
            report = self.check("blend", encode(blend(image=png())))
            self.assertEqual(report["texture_memory"]["runtime_bytes"], 4)
            for image in (None, png()):
                self.check("blend", encode(blend(image=image, path=b"//../secret.png\0")), "unsafe_reference")
        self.check("blend", blend(path=b"https://example.invalid/secret.png\0"), "unsafe_reference")
        self.check("blend", blend(image=png()[:12]), "invalid_image")

    def test_compressed_zstd_and_checksum(self):
        # Checksummed frames produced by compression.zstd from blend() above.
        frames = [
            "KLUv/SSxJQMA8oQRF4CrDuh0xGIcc+dPBp4IiQqbT2AGwBZTX8p7mIPnbfCyJyO16RiThb1jK+//2QOB"
            "ayhWrO/Fk2I9cPYENKCZUEAkt8rbVgsAY9gA+YaxyRGM5Gc8EHgoEsDAwGgwYB9gAsTgWSg=",
            "KLUv/STRjQMAIsUSGnA3bhD7yyKUNgEhURspWSKb94+k/v/3G0oBR7la0uKvKr7rZ3B56NYGhfRuTWD/"
            "iwYErABc3GRPDm4iY554YoY5zDumQM7SXFUoDwBjKAD5imHIEYzkZzwQeCgSwCAIARC6SQDg4IUQMGAfYAKs5cTe",
        ]
        for active, frame in zip(("", "driver"), frames):
            data = base64.b64decode(frame)
            self.assertEqual(decompress(data, 4096), blend(active))
            self.check("blend", data, "active_content" if active else None)
            self.check("blend", data[:-1] + bytes([data[-1] ^ 1]), "invalid_blend")
        raw = blend()
        combined = stored_zstd(raw[:100]) + stored_zstd(raw[100:])
        self.assertEqual(decompress(combined, len(raw)), raw)
        with self.assertRaises(ValueError):
            decompress(combined, len(raw) - 1)
        self.check("blend", combined)

    def test_truncation_and_expansion_limits(self):
        for data in (b"BLENDER17-01v0503", blend()[:-1], gzip.compress(blend())[:12],
                     stored_zstd(blend())[:12], blend().replace(b"STRC", b"NONE")):
            self.check("blend", data, "invalid_blend")
        for data in (gzip.compress(b"")[:-4] + u32(1 << 30), b"\x28\xb5\x2f\xfd\xe0" + struct.pack("<Q", 1 << 40)):
            self.check("blend", data, "size_limit")
        large = self.file("blend", b"")
        with large.open("wb") as stream:
            stream.truncate((256 << 20) + 1)
        self.assertEqual(xray(large)["reason"], "size_limit")

    def test_scene_formats_offline(self):
        samples = {
            "glb": glb(SCENE), "gltf": SCENE, "obj": MESH, "json": GRAPH, "usdc": usdc(),
            "stl": bytes(80) + u32(1) + bytes(50), "usda": b'#usda 1.0\ndef Xform "PrivateMesh" {}',
            "fbx": b'; FBX 7.4\nFBXHeaderExtension: {}\nObjects: {\n Material: 1, "Secret" {}\n}',
        }
        with patch("socket.socket.connect", side_effect=AssertionError), patch("subprocess.Popen", side_effect=AssertionError):
            for ext, data in samples.items():
                report = self.check(ext, data)
                self.assertEqual(report["format"], ext)
                if ext == "usdc":
                    self.assertTrue(report["diagnostics"]["header_only"])
        stl = (b"solid\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
               b"vertex 0 1 0\nendloop\nendfacet\nendsolid")
        self.assertEqual(self.check("stl", stl)["diagnostics"]["triangles"], 1)

    def test_external_and_parent_references(self):
        for uri in ("../secret", "/secret", "file:///secret", "https://example.invalid/secret",
                    "%2e%2e/secret", "%252e%252e/secret", "C:\\secret"):
            for ext, data in (
                ("gltf", dict(SCENE, images=[dict(uri=uri)])),
                ("glb", glb(dict(SCENE, extensions={"x": {"uri": uri}}))),
                ("obj", b"mtllib " + uri.encode() + b".mtl" + MESH),
                ("usda", f"#usda 1.0\n( subLayers = [@{uri}@] )".encode()),
                ("fbx", f'; FBX 7.4\nFBXHeaderExtension: {{}}\nObjects: {{ RelativeFilename: "{uri}" }}'.encode()),
            ):
                with self.subTest(ext=ext, uri=uri):
                    self.check(ext, data, "unsafe_reference")

    def test_material_options_and_symlinks(self):
        model = b"mtllib paint.mtl" + MESH
        material = self.root / "paint.mtl"
        material.write_bytes(b"newmtl Secret\nmap_Kd image.png")
        self.assertEqual(self.check("obj", model)["texture_memory"]["unestimated"], 1)
        material.write_bytes(b"map_Kd -s 1 1 1 ../secret.png")
        self.check("obj", model, "unsafe_reference")
        material.unlink()
        material.symlink_to(self.file("mtl", b"newmtl Secret"))
        self.check("obj", model, "unsafe_reference")
        self.check("obj", b"map_Kd ../secret.png" + MESH, "unsafe_reference")
        self.check("obj", b"mtllib subdir/paint.mtl" + MESH, "unsafe_reference")

    def test_binary_fbx_embedded_texture_and_relative_reference(self):
        def binary(relative):
            data = bytearray(b"Kaydara FBX Binary  \0\x1a\0" + u32(7400))

            def record(name, children=(), value=b""):
                start = len(data)
                data.extend(struct.pack("<IIIB", 0, bool(value), len(value), len(name)) + name + value)
                for child in children:
                    record(*child)
                if children:
                    data.extend(bytes(13))
                struct.pack_into("<I", data, start, len(data))

            original = b"/private/author/secret.png"
            image = png(16, 16)
            record(b"FBXHeaderExtension")
            record(b"Objects", [(b"Video", [
                (b"FileName", (), b"S" + u32(len(original)) + original),
                (b"RelativeFilename", (), b"S" + u32(len(relative)) + relative),
                (b"Content", (), b"R" + u32(len(image)) + image),
            ])])
            return bytes(data) + bytes(13)

        report = self.check("fbx", binary(b"image.png"))
        self.assertEqual(report["texture_memory"]["runtime_bytes"], 1024)
        self.check("fbx", binary(b"../secret.png"), "unsafe_reference")

    def test_graph_validation(self):
        node = GRAPH["nodes"][0]
        for data in (dict(GRAPH, unknown=True), dict(GRAPH, nodes=[dict(node, expression="secret")]),
                     dict(GRAPH, nodes=[dict(node, type="ShaderNodeScript")]),
                     dict(GRAPH, nodes=[dict(node, values={"Secret": 1})]),
                     b'{"x":' + b'[' * 511 + b'0' + b']' * 511 + b'}'):
            self.check("json", data, "invalid_node_graph")
        self.check("json", dict(GRAPH, nodes=[node, node]), "duplicate_node")
        self.check("json", b'{"key":0,"\\u006bey":1}', "duplicate_field")
        self.check("json", b'{"x":' + b'[' * 512 + b'0' + b']' * 512 + b'}', "size_limit")
        self.check("json", json.dumps(GRAPH).encode().ljust(262145), "size_limit")
        graph = dict(GRAPH, nodes=[node, dict(node, key="lamp", type="ShaderNodeEmission")],
                     links=[["lamp", "Emission", "secret", "Surface"]])
        self.check("json", graph)
        self.check("json", dict(graph, links=graph["links"] * 2), "duplicate_link")

    def test_texture_memory(self):
        jpeg = bytes.fromhex("ffd8ffc00011080001000103011100021100031100ffd9")
        webp = b"RIFF" + u32(22) + b"WEBPVP8X" + u32(10) + bytes(10)
        for ext, data, expected in (("jpg", jpeg, 4), ("jpeg", jpeg, 4), ("webp", webp, 4),
                                    ("exr", exr(), 8), ("png", png(6, 8), 192), ("png", png(6, 8, 0, 16), 96)):
            self.assertEqual(self.check(ext, data)["texture_memory"]["runtime_bytes"], expected)
            self.check(ext, data[:12], "invalid_image")
        path = self.root / "roughness.png"
        path.write_bytes(png(4096, 4096))
        row, = xray(path)["texture_memory"]["images"]
        self.assertEqual((row["runtime_bytes"], row["grayscale_bytes"], row["reduction_factor"]),
                         (67108864, 16777216, 4))

    def test_embedded_and_external_images(self):
        uri = "data:image/png;base64," + base64.b64encode(png()).decode()
        doc = dict(SCENE, images=[{"uri": uri}, {"uri": "Secret.png"}])
        memory = self.check("gltf", doc)["texture_memory"]
        self.assertEqual((memory["runtime_bytes"], memory["unestimated"]), (4, 1))
        raw = png(3, 4)
        doc = dict(SCENE, buffers=[dict(byteLength=len(raw))], bufferViews=[dict(buffer=0, byteLength=len(raw))],
                   images=[dict(bufferView=0, mimeType="image/png")])
        self.assertEqual(self.check("glb", glb(doc, raw))["texture_memory"]["runtime_bytes"], 48)
        doc["bufferViews"][0]["byteLength"] += 1
        self.check("glb", glb(doc, raw), "invalid_format")

    def test_bad_formats(self):
        for ext, data in (("glb", glb(SCENE)[:-1]), ("gltf", dict(SCENE, nodes=[dict(children=[0])])),
                          ("usdc", b"PXR-USDC"), ("usda", b"#usda 1.0\n{"), ("obj", blend()),
                          ("fbx", b"Kaydara FBX Binary  \0\x1a\0" + u32(7500) + bytes(22)),
                          ("stl", b"solid"), ("jpg", png()), ("obj", b"PK" + MESH), ("secret", b"bad")):
            self.assertFalse(xray(self.file(ext, data))["render_allowed"], ext)

    def test_support_card_cli_privacy(self):
        for path in (self.file("json", GRAPH), self.file("png", png()), self.file("obj", b"bad"),
                     self.root / "PrivateMissing.blend", "https://example.invalid/PrivateScene.blend"):
            with redirect_stdout(StringIO()) as output:
                code = main(["xray", "--support-card", "--json", str(path)])
            card = inspect_universal_3d(path, support_card=True)
            self.assertEqual(json.loads(output.getvalue()), card)
            self.assertEqual(code, int(not card["render_allowed"]))
            self.assertNotRegex(output.getvalue().lower(), "private|secret|diagnostics|warnings|example.invalid|/")

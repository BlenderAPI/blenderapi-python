"""Bounded, offline format checks adapted from the Universal 3D preflight corpus."""
import base64
import errno
from graphlib import TopologicalSorter
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from urllib.parse import unquote

from ._textures import inspect_image
from ._blend import inspect_blocks, GZIP, ZSTD, LIMIT, MIB, Blocked, require
from ._node_paste import validate_graph

SCHEMA = "blenderapi.universal_3d_preflight.v1"
TEXT_LIMIT = 16 * MIB
MAX_ASSETS = 512
UTILITY = re.compile(r"(?:roughness|metallic|bump|height|occlusion|(?:^|[._ -])ao(?:[._ -]|$))", re.I)
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".exr"}


def parse_json(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate_field")
        return obj

    def finite(value):
        number = float(value)
        require(math.isfinite(number), "invalid_number")
        return number

    require(len(raw) <= TEXT_LIMIT, "size_limit")
    try:
        data = json.loads(raw.decode("utf8"), object_pairs_hook=unique, parse_float=finite, parse_constant=finite)
    except RecursionError:
        raise Blocked("size_limit") from None
    require(isinstance(data, dict))
    # Match the browser's 512-container limit without recursing on the input.
    if raw.count(b"{") + raw.count(b"[") > 512:
        end = object()
        stack = [iter(data.values())]
        while stack:
            value = next(stack[-1], end)
            if value is end:
                stack.pop()
            elif isinstance(value, (dict, list)):
                require(len(stack) < 512, "size_limit")
                stack.append(iter(value.values() if isinstance(value, dict) else value))
    return data


def integer(value, minimum=0):
    require(type(value) is int and minimum <= value <= LIMIT)
    return value


def reference(uri):
    # Decode once. Residual escapes, drive letters and network paths are unsafe.
    require(isinstance(uri, str) and 0 < len(uri) <= 4096, "unsafe_reference")
    name = unquote(uri, errors="strict")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    require(parts and ".." not in parts and not name.startswith("/") and name.strip() == name
            and not re.search(r"[\\:%?#\x00-\x1f\x7f]", name), "unsafe_reference")
    return "/".join(parts)


class Scan:
    def __init__(self, path):
        self.path = path
        self.info = {}
        self.warnings = []
        self.textures = {}
        self.remaining = LIMIT
        self.references = 0

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)

    def read(self, path, limit=LIMIT):
        # Check the opened descriptor. Sidecars may never redirect a read.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        require(not path.is_symlink(), "unsafe_reference")
        with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as stream:
            info = os.fstat(stream.fileno())
            require(stat.S_ISREG(info.st_mode), "invalid_file")
            size = info.st_size
            require(0 < size <= min(self.remaining, limit), "size_limit")
            self.remaining -= size
            data = stream.read(size + 1)
            require(len(data) == size == os.fstat(stream.fileno()).st_size, "invalid_file")
            return data

    def reference(self, uri):
        self.references += 1
        require(self.references <= MAX_ASSETS, "asset_limit")
        return reference(uri)

    def texture(self, key, data=None, utility=False, packed=False, expected=None):
        if key in self.textures:
            return
        require(len(self.textures) < MAX_ASSETS, "asset_limit")
        row = inspect_image(data[:MIB]) if data else None
        if data is not None and expected:
            require(row and row["format"] == expected, "invalid_image")
        self.textures[key] = row
        if data is not None and not row:
            self.warn("Unrecognized image metadata. Texture memory is a partial estimate.")
        if row and utility and not packed and row["bytes_per_pixel"] == 4:
            row.update(grayscale_bytes=row["runtime_bytes"] // 4, reduction_factor=4.0)
            self.warn("Capsule 28: a single scalar map can use grayscale PNG. "
                      "Check for packed channels and alpha first.")

    def result(self, kind, tier):
        images = [x for x in self.textures.values() if x]
        return dict(schema_version=SCHEMA, format=kind, risk="review" if self.warnings else "clean",
                    render_allowed=True, fidelity_tier=tier, diagnostics=self.info, warnings=self.warnings,
                    texture_memory=dict(images=images, unestimated=len(self.textures)-len(images),
                                        runtime_bytes=sum(x["runtime_bytes"] for x in images)))


def standalone_image(scan, raw):
    kind = scan.path.suffix[1:].lower()
    row = inspect_image(raw[:MIB])
    require(row and row["format"] == ("jpeg" if kind == "jpg" else kind), "invalid_image")
    scan.texture(0, raw, bool(UTILITY.search(scan.path.name)))
    scan.info.update(row)
    return "texture_only"


def node_paste(scan, raw):
    require(len(raw) <= 262144, "size_limit")
    graph = parse_json(raw)
    schema = validate_graph(graph)
    require(schema, "invalid_node_graph")
    nodes, inputs, order = {}, set(), TopologicalSorter()
    for node in graph["nodes"]:
        require(node["key"] not in nodes, "duplicate_node")
        nodes[node["key"]] = schema["$defs"][node["type"]]
        if "ramp" in node:
            stops = [stop["position"] for stop in node["ramp"]["stops"]]
            require(stops == sorted(stops), "invalid_ramp")
    for a, output, b, target in graph["links"]:
        src = nodes[a]["x-outputs"][output]
        dst = nodes[b]["x-inputs"][target]
        require(src == dst or {src, dst} <= {"VALUE", "INT", "BOOLEAN", "VECTOR", "RGBA"}
                or {src, dst} == {"ROTATION", "VECTOR"}, "invalid_link")
        require((b, target) not in inputs, "duplicate_link")
        inputs.add((b, target))
        order.add(b, a)
    order.prepare()
    scan.info.update(tree=graph["tree"], nodes=len(nodes), links=len(inputs))
    return "node_paste"


def glb_chunks(raw):
    require(struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw)))
    pos, chunks = 12, []
    while pos < len(raw):
        length, tag = struct.unpack_from("<I4s", raw, pos)
        pos += 8
        require(len(chunks) < 2 and tag == (b"JSON", b"BIN\0")[len(chunks)]
                and length and length % 4 == 0 and pos + length <= len(raw))
        chunks.append(raw[pos:pos+length])
        pos += length
    require(chunks)
    return chunks[0], chunks[1] if len(chunks) == 2 else None


def data_uri(uri, image):
    header, encoded = uri.split(",", 1)
    allowed = ("image/png", "image/jpeg", "image/webp", "image/x-exr") if image else (
        "application/octet-stream", "application/gltf-buffer")
    require(header in {"data:" + mime + ";base64" for mime in allowed})
    require(encoded and len(encoded) % 4 == 0 and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", encoded))
    return base64.b64decode(encoded, validate=True)


def gltf_references(doc, views):
    """Bound core array references and accessor ranges before using the asset."""
    def index(section, value):
        require(integer(value) < len(doc.get(section, [])), "invalid_reference")
        return value

    if "scene" in doc:
        index("scenes", doc["scene"])
    order = TopologicalSorter()
    for scene in doc.get("scenes", []):
        require(isinstance(scene.get("nodes", []), list))
        for node in scene.get("nodes", []):
            index("nodes", node)
    for number, node in enumerate(doc.get("nodes", [])):
        if "mesh" in node:
            index("meshes", node["mesh"])
        require(isinstance(node.get("children", []), list))
        for child_node in node.get("children", []):
            order.add(index("nodes", child_node), number)
    order.prepare()
    for mesh in doc.get("meshes", []):
        require(isinstance(mesh["primitives"], list) and mesh["primitives"])
        for primitive in mesh["primitives"]:
            require(isinstance(primitive["attributes"], dict) and primitive["attributes"])
            for attr in primitive["attributes"].values():
                index("accessors", attr)
            if "indices" in primitive:
                index("accessors", primitive["indices"])
            if "material" in primitive:
                index("materials", primitive["material"])
    for accessor in doc.get("accessors", []):
        unit = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[accessor["componentType"]]
        components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
        width = unit * components[accessor["type"]]
        count = integer(accessor["count"], 1)
        if "bufferView" in accessor:
            view = index("bufferViews", accessor["bufferView"])
            _, start, end = views[view]
            stride = integer(doc["bufferViews"][view].get("byteStride", width), width)
            require(integer(accessor.get("byteOffset", 0)) + stride * (count-1) + width <= end - start)
    for texture in doc.get("textures", []):
        if "source" in texture:
            index("images", texture["source"])
        else:
            require(isinstance(texture.get("extensions"), dict) and texture["extensions"])


def gltf(scan, raw):
    text, binary = glb_chunks(raw) if scan.path.suffix.lower() == ".glb" else (raw, None)
    doc = parse_json(text)
    require(doc["asset"]["version"] == "2.0")
    for key in ("buffers", "bufferViews", "images", "materials", "textures", "accessors", "meshes",
                "nodes", "scenes", "extensionsUsed", "extensionsRequired"):
        if key in doc:
            require(isinstance(doc[key], list) and doc[key])
            if key.startswith("extensions"):
                require(all(isinstance(x, str) for x in doc[key]))
            else:
                require(all(isinstance(x, dict) for x in doc[key]))
    # Also check URI fields in extension objects, even if we cannot interpret their semantics.
    def check_uris(obj):
        if isinstance(obj, list):
            for value in obj:
                check_uris(value)
        elif isinstance(obj, dict):
            for key, value in obj.items():
                if key == "uri":
                    require(isinstance(value, str))
                    if not value.startswith("data:"):
                        reference(value)
                else:
                    check_uris(value)
    check_uris(doc)
    buffers, views = [], []
    external_buffers = external_images = 0
    for index, spec in enumerate(doc.get("buffers", [])):
        size = integer(spec["byteLength"], 1)
        uri = spec.get("uri")
        if "uri" not in spec:
            require(index == 0 and binary is not None and size <= len(binary) <= size + 3
                    and not any(binary[size:]))
            data, binary = binary, None
        elif uri.startswith("data:"):
            data = data_uri(uri, False)
        else:
            external_buffers += 1
            scan.reference(uri)
            data = None
        require(data is None or len(data) >= size)
        buffers.append((data, size))
    require(binary is None)
    for view in doc.get("bufferViews", []):
        data, size = buffers[integer(view["buffer"])]
        start = integer(view.get("byteOffset", 0))
        end = start + integer(view["byteLength"], 1)
        require(end <= size)
        views.append((data, start, end))
    gltf_references(doc, views)

    materials = doc.get("materials", [])
    extensions = set(doc.get("extensionsUsed", [])) | set(doc.get("extensionsRequired", []))
    utility, packed = set(), set()
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness", {})
        require(isinstance(pbr, dict) and isinstance(mat.get("extensions", {}), dict))
        extensions.update(mat.get("extensions", {}))
        for obj, field, targets in ((mat, "occlusionTexture", utility), (pbr, "metallicRoughnessTexture", packed),
                                    (pbr, "baseColorTexture", packed), (mat, "normalTexture", packed)):
            if field in obj:
                texture = doc["textures"][integer(obj[field]["index"])]
                targets.add(integer(texture["source"]))
    images = doc.get("images", [])
    require(not (utility | packed) or max(utility | packed) < len(images))
    for index, image in enumerate(images):
        require(("uri" in image) != ("bufferView" in image))
        key, data = index, None
        mime = image.get("mimeType")
        if "bufferView" in image:
            require(image["mimeType"] in ("image/png", "image/jpeg", "image/webp", "image/x-exr"))
            buf, start, end = views[integer(image["bufferView"])]
            if buf is not None:
                data = buf[start:min(start + MIB, end)]
        elif image["uri"].startswith("data:"):
            data = data_uri(image["uri"], True)
            declared = image["uri"][5:].split(";", 1)[0]
            require(mime is None or mime == declared, "invalid_image")
            mime = declared
        else:
            external_images += 1
            key = scan.reference(image["uri"])
        if mime in ("image/png", "image/jpeg", "image/webp", "image/x-exr"):
            scan.info.setdefault("image_mime_types", []).append(mime)
        scalar = index in utility or bool(UTILITY.search(image.get("name", "")))
        scan.texture(key, data, scalar, index in packed, mime.split("/")[-1].removeprefix("x-") if data is not None else None)
    if external_buffers or external_images:
        scan.warn("Bundle all external buffers and textures with this file or export GLB.")
    known = {"KHR_materials_" + k for k in ("transmission", "clearcoat", "ior")}
    scan.info.update(meshes=len(doc.get("meshes", [])), materials=len(materials), pbr_materials=sum("pbrMetallicRoughness" in m for m in materials),
                     extensions=sorted(extensions & known), embedded_images=len(images)-external_images,
                     external_images=external_images, external_buffers=external_buffers)
    return "native_parity"


def lines(raw):
    require(b"\0" not in raw)
    for line in io.StringIO(raw.decode("utf-8-sig")):
        fields = line.partition("#")[0].strip().split(None, 1)
        if fields:
            yield fields[0].lower(), fields[1] if len(fields) == 2 else ""


def map_name(value):
    # Options precede a filename which may itself contain spaces.
    parts = value.split()
    require(len(parts) <= 64)
    while parts and parts[0].startswith("-"):
        option = parts.pop(0)
        if option in ("-o", "-s", "-t"):
            float(parts.pop(0))
            for _ in range(2):
                if parts and re.fullmatch(r"[+\-\d.eE]+", parts[0]):
                    float(parts.pop(0))
        else:
            require(option in ("-bm", "-boost", "-mm", "-texres", "-imfchan", "-type", "-clamp",
                               "-blendu", "-blendv", "-cc", "-colorspace"))
            del parts[:2 if option == "-mm" else 1]
    return " ".join(parts).strip('"')


def obj(scan, raw):
    counts, libraries, faces = dict(v=0, vt=0, vn=0), [], 0
    for tag, value in lines(raw):
        require(tag not in ("call", "csh", "shadow_obj", "trace_obj") and not value.endswith("\\"))
        if tag in counts:
            coords = value.split()
            require((1 if tag == "vt" else 3) <= len(coords) <= 7
                    and all(math.isfinite(float(v)) for v in coords))
            counts[tag] += 1
        elif tag == "f":
            refs = value.split()
            require(len(refs) >= 3)
            for ref in refs:
                indices = ref.split("/")
                require(1 <= len(indices) <= 3 and indices[0])
                for field, index in zip(counts, indices):
                    if index:
                        require(0 < abs(int(index)) <= counts[field])
            faces += 1
        elif tag.startswith("map_") or tag in ("bump", "disp", "decal", "norm", "refl"):
            # Nonstandard exporters can inline material directives in the mesh.
            scan.reference(map_name(value))
        elif tag == "mtllib":
            names = re.split(r"(?i)(?<=\.mtl)\s+", value.strip('"'))
            libraries.extend(scan.reference(name) for name in names)
    require(faces and counts["v"] >= 3)
    scan.info.update(faces=faces, mtllib=bool(libraries))
    if not libraries:
        libraries = [scan.path.with_suffix(".mtl").name]
    for name in dict.fromkeys(libraries):
        require(name.lower().endswith(".mtl") and "/" not in name and "\\" not in name, "unsafe_reference")
        try:
            material = scan.read(scan.path.with_name(name), TEXT_LIMIT)
        except FileNotFoundError:
            if scan.info["mtllib"]:
                scan.warn("A material library is missing. Check texture paths before rendering.")
            continue
        for tag, value in lines(material):
            require(tag not in ("call", "csh") and not value.endswith("\\"))
            if tag.startswith("map_") or tag in ("bump", "disp", "decal", "norm", "refl"):
                scan.texture(scan.reference(map_name(value)))
    scan.info.update(vertices=counts["v"], normals=counts["vn"], uv_coordinates=counts["vt"])
    scan.warn("Capsule 2: OBJ can bake scale into vertices. Check world dimensions.")
    scan.warn("Capsule 21: normal-mapped ceramic measured 23.45 dB. Check image paths and "
              "Non-Color settings or export GLB.")
    return "check_materials"


def usd(scan, raw):
    if scan.path.suffix.lower() == ".usdc":
        require(raw.startswith(b"PXR-USDC"))
        toc, = struct.unpack_from("<Q", raw, 16)
        require(88 <= toc <= len(raw) - 8)
        count, = struct.unpack_from("<Q", raw, toc)
        require(0 < count <= 64 and toc + 8 + count * 32 <= len(raw))
        sections = set()
        for i in range(count):
            name, start, size = struct.unpack_from("<16sQQ", raw, toc + 8 + 32*i)
            require(0 < name.find(b"\0") and start + size <= toc)
            sections.add(name.partition(b"\0")[0])
        require({b"TOKENS", b"FIELDS", b"PATHS", b"SPECS"} <= sections)
        scan.info["header_only"] = True
        scan.warn("Binary USD requires full layer and dependency checks before rendering.")
    else:
        text = raw.decode()
        require(re.match(r"#usda 1\.0(?:\s|$)", text) and "\0" not in text)
        require("@@@" not in text, "unsafe_reference")
        assets, stack = set(), []
        pairs = {"{": "}", "[": "]", "(": ")"}
        tokens = r"""#[^\n]*|\"\"\"[\s\S]*?\"\"\"|"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|@[^@\r\n]+@|[@{}()[\]"']"""
        for match in re.finditer(tokens, text):
            token = match[0]
            if token.startswith("@"):
                assets.add(reference(token[1:-1]))
                require(len(assets) <= MAX_ASSETS, "asset_limit")
            elif token in pairs:
                stack.append(pairs[token])
            elif len(token) == 1 and token != "#":
                require(stack and stack.pop() == token)
        require(not stack)
        body = re.sub(r"^[ \t]*#[^\n]*", "", text[9:], flags=re.M).lstrip()
        require(not body or re.match(r"""(?:\(|(?:def|over|class)\s+(?:[\w:]+\s+)?["'])""", body))
        for name in assets:
            if Path(name).suffix.lower() in IMAGES:
                scan.texture(name)
        scan.info.update(opacity_or_alpha=bool(re.search(r"opacity|alpha|\bblend\b", text, re.I)),
                         external_assets=len(assets))
    scan.warn("Capsule 21: USDA alpha measured 25.24 dB. Verify opacity and alpha blending after import.")
    return "check_materials"


def fbx_nodes(raw):
    """Iterate bounded properties without expanding arrays or decoding geometry."""
    version, = struct.unpack_from("<I", raw, 23)
    require(6000 <= version < 8000)
    header = struct.Struct("<QQQB" if version >= 7500 else "<IIIB")
    pos, parents = 27, []
    while True:
        end, count, size, length = header.unpack_from(raw, pos)
        pos += header.size
        if not end:
            require(not (count or size or length))
            if not parents:
                return
            require(pos == parents.pop()[1])
            continue
        limit = parents[-1][1] if parents else len(raw)
        require(length and pos + length + size <= end <= limit and count <= size)
        name = raw[pos:pos+length]
        pos += length
        material = (len(parents) == 3 and parents[0][0] == b"Objects" and parents[1][0] == b"Material"
                    and parents[2][0] in (b"Properties70", b"Properties60"))
        yield parents[-1] if parents else (None, 0), name, pos, size, material
        pos += size
        if pos < end:
            require(len(parents) < 128)
            parents.append((name, end))


TRANSMISSION = {b"transmission", b"transmission weight", b"transparencyfactor", b"opacity"}


def transmits(key, value):
    return math.isfinite(value) and (0 <= value < 1 if key == b"opacity" else value > 0)


def binary_transmission(raw, pos, end, key, fields):
    # Metadata strings follow the property name. Only read a single numeric scalar.
    for _ in range(fields):
        require(pos+5 <= end and raw[pos] == ord("S"))
        pos += 5 + struct.unpack_from("<I", raw, pos+1)[0]
    require(pos < end)
    fmt = {68: "<d", 70: "<f", 73: "<i", 76: "<q", 89: "<h", 67: "<B"}.get(raw[pos])
    if not fmt or pos+1+struct.calcsize(fmt) != end:
        return False
    return transmits(key, struct.unpack_from(fmt, raw, pos+1)[0])


def ascii_transmission(raw):
    # Disregard template defaults, texture names, comments and color multipliers.
    field = rb'(?:P|Property):\s*"(Transmission(?: Weight)?|TransparencyFactor|Opacity)"'
    scalar = rb'(?:\s*,\s*"[^"\r\n]*"){2,3}\s*,\s*([+.\deE-]+)\s*(?=[;}\r\n]|$)'
    for block in re.finditer(rb'(?:^|[\r\n{])[ \t]*Material:[^{}\r\n]*(?:\r?\n[ \t]*)?\{([^}]*)', raw, re.I):
        for match in re.finditer(rb'(?:^|[\r\n{])[ \t]*'+field+scalar, block[1], re.I):
            try:
                if transmits(match[1].lower(), float(match[2])):
                    return True
            except ValueError:
                continue
    return False


def fbx(scan, raw):
    # Inspect object properties rather than searching compressed geometry or
    # templates for words like Material. Never open referenced media.
    paths, embedded = {}, {}
    if raw.startswith(b"Kaydara FBX Binary  \0\x1a\0"):
        roots, objects, properties = set(), set(), set()
        for (parent, owner), name, pos, size, material in fbx_nodes(raw):
            if parent is None:
                roots.add(name)
            elif parent == b"Objects":
                objects.add(name)
            if name in (b"P", b"Property") and size >= 5 and raw[pos] == ord("S"):
                length, = struct.unpack_from("<I", raw, pos+1)
                require(length <= size - 5)
                prop = raw[pos+5:pos+5+min(length, 128)].lower()
                if prop in (b"clearcoat", b"coat weight", b"clear coat"):
                    properties.add(prop)
                if material and prop in TRANSMISSION and binary_transmission(
                        raw, pos+5+length, pos+size, prop, 3 if name == b"P" else 2):
                    properties.add(b"transmission")
            if parent in (b"Video", b"Texture") and name.lower() in (b"filename", b"relativefilename", b"content") and size:
                require(size >= 5 and raw[pos] in b"SR")
                length, = struct.unpack_from("<I", raw, pos+1)
                require(length == size - 5)
                if name.lower() == b"content" and length:
                    embedded[owner] = raw[pos+5:pos+5+min(length, MIB)]
                elif length:
                    require(length <= 4096)
                    path = raw[pos+5:pos+5+length]
                    # Blender exports an author-machine FileName alongside
                    # RelativeFilename, even for media embedded in the FBX.
                    if name.lower() == b"relativefilename":
                        reference(path.decode().replace("\\", "/"))
                    if name.lower() == b"relativefilename" or owner not in paths:
                        paths[owner] = path
                require(len(paths) + len(embedded) <= MAX_ASSETS)
        require({b"FBXHeaderExtension", b"Objects"} <= roots)
        scan.info.update(materials=b"Material" in objects, images=bool({b"Texture", b"Video"} & objects),
                         transmission=b"transmission" in properties,
                         clearcoat=bool(properties & {b"clearcoat", b"coat weight", b"clear coat"}))
    else:
        require(len(raw) <= TEXT_LIMIT, "size_limit")
        raw.decode("utf8")
        require(b"\0" not in raw and re.match(rb"\s*; FBX [0-9]", raw) and b"FBXHeaderExtension:" in raw
                and b"Objects:" in raw and raw.count(b"{") == raw.count(b"}") > 0)
        scan.info.update(materials=bool(re.search(rb"Material:", raw, re.I)),
                         transmission=ascii_transmission(raw),
                         clearcoat=bool(re.search(rb"Clear[ _]?Coat|Coat Weight", raw, re.I)),
                         images=bool(re.search(rb"FileName|TextureVideoClip|RelativeFilename", raw, re.I)))
        for m in re.finditer(rb'\b(?:Relative)?Filename\s*:\s*"([^"]+)"', raw, re.I):
            require(len(paths) < MAX_ASSETS)
            paths[m.start()] = m[1]
    bundled = set()
    for owner, header in embedded.items():
        name = paths.get(owner, b"")
        bundled.add(name)
        scan.texture(owner, header, bool(UTILITY.search(name.decode("utf8"))))
    for name in sorted(set(paths.values()) - bundled):
        scan.texture(scan.reference(name.decode("utf8").replace("\\", "/")))
    scan.warn("Capsule 21: FBX glass 9.60 dB, clearcoat 26.99 dB vs GLB >=61.4 dB (rounded). "
              "Export .glb for PBR parity.")
    return "check_materials"


def stl(scan, raw):
    count = struct.unpack_from("<I", raw, 80)[0] if len(raw) >= 84 else 0
    if count and len(raw) == 84 + 50 * count:
        for triangle in struct.iter_unpack("<12f2x", memoryview(raw)[84:]):
            require(all(map(math.isfinite, triangle)))
    else:
        require(len(raw) <= TEXT_LIMIT)
        rows = (line.strip().split() for line in raw.decode("ascii").splitlines() if line.strip())
        require(next(rows)[0] == "solid")
        count = 0
        for row in rows:
            if row[0] == "endsolid":
                require(count and next(rows, None) is None)
                break
            require(row[:2] == ["facet", "normal"] and len(row) == 5 and all(map(math.isfinite, map(float, row[2:]))))
            require(next(rows) == ["outer", "loop"])
            for _ in range(3):
                v = next(rows)
                require(len(v) == 4 and v[0] == "vertex" and all(map(math.isfinite, map(float, v[1:]))))
            require(next(rows) == ["endloop"] and next(rows) == ["endfacet"])
            count += 1
        else:
            raise Blocked("invalid_format")
    scan.info.update(triangles=count, auto_material_required=True)
    scan.warn("Capsule 2: STL loses UVs and materials. "
              "Apply an automatic material preset.")
    return "geometry_only"


READERS = dict(blend=inspect_blocks, glb=gltf, gltf=gltf, usda=usd, usdc=usd, obj=obj, fbx=fbx, stl=stl, json=node_paste)
READERS.update({ext[1:]: standalone_image for ext in IMAGES})


def inspect_universal_3d(path, *, support_card=False):
    """Inspect a local asset without running Blender or fetching dependencies."""
    kind = "unknown"
    try:
        name = os.fspath(path)
        require(isinstance(name, str), "invalid_file")
        path = Path(name)
        kind = path.suffix[1:].lower()
        require(kind in READERS, "unsupported_format")
        require(not re.match(r"^(?:[a-z]+:|[\\/]{2})", name, re.I)
                or re.match(r"^[a-z]:[\\/]", name, re.I), "unsafe_reference")
        scan = Scan(path)
        limit = TEXT_LIMIT if kind in ("gltf", "obj", "usda") else LIMIT
        raw = scan.read(path, 262144 if kind == "json" else limit)
        require(not raw.startswith(b"PK"), "unsupported_archive")
        require(kind == "blend" or not raw.startswith((b"BLENDER", GZIP, ZSTD)))
        tier = READERS[kind](scan, raw)
        report = scan.result(kind, tier)
    except Blocked as exc:
        reason = str(exc)
    except OSError as exc:
        reason = "unsafe_reference" if exc.errno == errno.ELOOP else "invalid_file"
    except (ValueError, KeyError, TypeError, AttributeError, IndexError, struct.error,
            OverflowError, RecursionError, StopIteration, EOFError):
        reason = "invalid_input"
    else:
        if not support_card:
            return report
        memory = report["texture_memory"]
        return dict(format=kind, risk=report["risk"], render_allowed=True,
                    texture_memory=dict(runtime_bytes=memory["runtime_bytes"],
                                        estimated=len(memory["images"]), unestimated=memory["unestimated"]))
    report = dict(format=kind if kind in READERS else "unknown", risk="high_risk",
                  render_allowed=False, reason=reason)
    if not support_card:
        report["schema_version"] = SCHEMA
    return report


xray = inspect_universal_3d

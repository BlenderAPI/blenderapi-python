"""Bounded Blender file block and structure table inspection. No scene execution."""
import gzip
import io
import re
import struct
import zlib

MIB = 1 << 20
LIMIT = 256 * MIB
GZIP = b"\x1f\x8b"
ZSTD = b"\x28\xb5\x2f\xfd"


class Blocked(Exception):
    """Only controlled reason codes may leave the preflight reader."""


def require(ok, reason="invalid_format"):
    if not ok:
        raise Blocked(reason)


def _unpack(raw):
    if raw.startswith(GZIP):
        if len(raw) >= 18:
            require(int.from_bytes(raw[-4:], "little") <= LIMIT, "size_limit")
        stream = gzip.open(io.BytesIO(raw), "rb")
    elif raw.startswith(ZSTD):
        flags = raw[4]
        single = bool(flags & 32)
        width = (int(single), 2, 4, 8)[flags >> 6]
        offset = 5 + int(not single) + (0, 1, 2, 4)[flags & 3]
        size = int.from_bytes(raw[offset:offset + width], "little") + (256 if width == 2 else 0)
        require(size <= LIMIT, "size_limit")
        try:
            from compression import zstd
        except ImportError:
            from ._zstd import decompress
            return decompress(raw, LIMIT)
        try:
            with zstd.open(io.BytesIO(raw), options={zstd.DecompressionParameter.window_log_max: 28}) as stream:
                data = stream.read(LIMIT + 1)
        except zstd.ZstdError:
            raise Blocked("invalid_blend") from None
        require(len(data) <= LIMIT, "size_limit")
        return data
    else:
        return raw
    with stream:
        data = stream.read(LIMIT + 1)
    require(len(data) <= LIMIT, "size_limit")
    return data


def _structures(data, endian):
    # Type names in the schema are declarations. Only a block actually using
    # a ChannelDriver structure constitutes a driver.
    pos = 4
    require(data.startswith(b"SDNA"), "invalid_blend")

    def table(tag):
        nonlocal pos
        pos = (pos + 3) & ~3
        require(data[pos:pos+4] == tag, "invalid_blend")
        count, = struct.unpack_from(endian + "I", data, pos + 4)
        pos += 8
        require(count <= 65536, "size_limit")
        return count

    def strings(tag):
        nonlocal pos
        for _ in range(table(tag)):
            end = data.index(0, pos, pos + 1025)
            yield data[pos:end]
            pos = end + 1

    names = sum(1 for _ in strings(b"NAME"))
    types = list(strings(b"TYPE"))
    pos = (pos + 3) & ~3
    require(data[pos:pos+4] == b"TLEN", "invalid_blend")
    pos += 4 + 2 * len(types)
    pair = struct.Struct(endian + "HH")
    structures = []
    for _ in range(table(b"STRC")):
        index, count = pair.unpack_from(data, pos)
        structures.append(types[index])
        pos += 4
        for _ in range(count):
            field_type, field_name = pair.unpack_from(data, pos)
            require(field_type < len(types) and field_name < names, "invalid_blend")
            pos += 4
    require(structures and pos == len(data), "invalid_blend")
    return structures


def _blocks(raw, endian, wide, pos):
    layout = "4sI8xqq" if wide else ("4sI8xII" if raw[7:8] == b"-" else "4sI4xII")
    header = struct.Struct(endian + layout)
    while pos < len(raw):
        tag, first, second, count = header.unpack_from(raw, pos)
        index, size = (first, second) if wide else (second, first)
        pos += header.size
        require(0 <= size <= len(raw) - pos and count >= 0, "invalid_blend")
        if tag == b"ENDB":
            require(not size and pos == len(raw), "invalid_blend")
            return
        yield tag, index, pos, size
        pos += size
    raise Blocked("invalid_blend")


def _audit(scan, raw):
    wide = raw[7:9].isdigit()
    pattern = rb"BLENDER\d\d[_48-]01([vV])\d{4}" if wide else rb"BLENDER[_-]([vV])\d{3}"
    match = re.match(pattern, raw)
    require(match, "invalid_blend")
    pos = int(raw[7:9]) if wide else 12
    require(pos >= match.end(), "invalid_blend")
    endian = "<" if match[1] == b"v" else ">"
    structures = None
    used = set()
    owner = None
    scenes = meshes = 0
    missing = packed = False
    pending_images = set()
    for tag, index, start, size in _blocks(raw, endian, wide, pos):
        if tag == b"TX\0\0":
            raise Blocked("active_content")
        if tag != b"DATA":
            for key in pending_images:
                scan.texture(key)
                missing = True
            pending_images.clear()
            owner = tag
        if tag == b"DNA1":
            require(structures is None and size <= 4 * MIB, "invalid_blend")
            structures = _structures(raw[start:start+size], endian)
        elif tag == b"SC\0\0":
            scenes += 1
        elif tag == b"ME\0\0":
            meshes += 1
        elif tag in (b"IM\0\0", b"LI\0\0"):
            data = raw[start:start+min(size, MIB)]
            for path in data.split(b"\0"):
                if path.startswith(b"//"):
                    key = scan.reference(path[2:].decode())
                    if tag == b"IM\0\0":
                        pending_images.add(key)
                    else:
                        missing = True
                elif re.match(rb"(?:[a-zA-Z]+:|/|\\|\.\.[/\\])", path) and path.isascii() and len(path) > 2:
                    raise Blocked("unsafe_reference")
        elif tag == b"DATA":
            require(index < 65536, "invalid_blend")
            used.add(index)
            if owner == b"IM\0\0":
                prefix = raw[start:start+min(size, 4)]
                kind = {b"\x89PNG": "png", b"RIFF": "webp", b"v/1\x01": "exr"}.get(prefix)
                if kind or prefix.startswith(b"\xff\xd8"):
                    scan.texture(start, raw[start:start+min(size, MIB)], expected=kind or "jpeg")
                    pending_images.clear()
                    packed = True
    require(structures and (not used or max(used) < len(structures)), "invalid_blend")
    require(all(structures[i] not in (b"ChannelDriver", b"Text") for i in used), "active_content")
    require(scenes, "missing_scene")
    if missing:
        scan.warn("Pack external images and linked libraries before rendering.")
    if packed:
        scan.warn("Repeat packed asset checks before rendering.")
    scan.info.update(missing_pack_risk=missing, mesh_count=meshes)
    return "native"


def inspect_blocks(scan, raw):
    try:
        return _audit(scan, _unpack(raw))
    except (struct.error, IndexError, ValueError, EOFError, OSError, zlib.error):
        raise Blocked("invalid_blend") from None

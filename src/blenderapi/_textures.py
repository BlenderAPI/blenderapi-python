"""Read texture metadata without decoding pixels. Cycles texture memory estimates from Capsule 28."""
import struct
import zlib

PNG = b"\x89PNG\r\n\x1a\n"
EXR = b"v/1\x01"


def png_stride(data, bits, mode):
    if bits not in {0: (1, 2, 4, 8, 16), 2: (8, 16), 3: (1, 2, 4, 8),
                    4: (8, 16), 6: (8, 16)}[mode]:
        raise ValueError
    size = 2 if bits == 16 else 1
    if mode == 0:
        # A grayscale transparency key expands the scalar into four components.
        pos = 33
        while True:
            length, tag = struct.unpack_from(">I4s", data, pos)
            if tag == b"IDAT":
                return size
            if tag == b"tRNS":
                if length != 2 or pos + 14 > len(data):
                    raise ValueError
                break
            pos += 12 + length
    return 4 * size


def jpeg(data):
    pos = 2
    while pos < len(data) and data[pos] == 255:
        pos += 1
        if data[pos] == 255:
            continue
        marker = data[pos]
        length, = struct.unpack_from(">H", data, pos + 1)
        if length < 2 or pos + 1 + length > len(data):
            break
        if marker in (192, 193, 194):
            depth, h, w, channels = struct.unpack_from(">BHHB", data, pos + 3)
            if depth == 8 and channels in (1, 3) and length == 8 + channels * 3:
                return w, h, 1 if channels == 1 else 4
            break
        pos += 1 + length
    raise ValueError


def webp(data):
    riff_size, _, _, size = struct.unpack_from("<I4s4sI", data, 4)
    if size < 5 or size + 12 > riff_size:
        raise ValueError
    code = data[12:16]
    if code == b"VP8X" and size == 10 and data[21:24] == bytes(3):
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little"), 4
    if code == b"VP8L" and data[20] == 47:
        bits, = struct.unpack_from("<I", data, 21)
        return (bits & 16383) + 1, (bits >> 14 & 16383) + 1, 4
    if code == b"VP8 " and size >= 10 and data[23:26] == b"\x9d\x01\x2a":
        w, h = struct.unpack_from("<HH", data, 26)
        return w & 16383, h & 16383, 4
    raise ValueError


def exr(data):
    # Reject multipart, deep and subsampled channels. No
    # allocation was measured for them. dataWindow can have a nonzero origin.
    version, = struct.unpack_from("<I", data, 4)
    if version & 0x1800 or version & 255 != 2:
        raise ValueError
    pos, attrs = 8, {}
    while data[pos]:
        end = data.index(0, pos)
        key = data[pos:end]
        pos, end = end + 1, data.index(0, end + 1)
        kind = data[pos:end]
        length, = struct.unpack_from("<I", data, end + 1)
        pos = end + 5
        if not (1 <= len(key) <= 255 and 1 <= len(kind) <= 255):
            raise ValueError
        if pos + length >= len(data) or len(attrs) >= 1024 or key in attrs:
            raise ValueError
        attrs[key] = (kind, data[pos:pos + length])
        pos += length
    if attrs[b"dataWindow"][0] != b"box2i" or attrs[b"channels"][0] != b"chlist":
        raise ValueError
    x, y, right, top = struct.unpack("<4i", attrs[b"dataWindow"][1])
    channels = attrs[b"channels"][1]
    pos, types = 0, {}
    while channels[pos]:
        end = channels.index(0, pos)
        depth, sx, sy = struct.unpack_from("<i4xii", channels, end + 1)
        if end-pos > 255 or (sx, sy) != (1, 1) or channels[pos:end] in types:
            raise ValueError
        types[channels[pos:end]] = depth
        pos = end + 17
    if pos + 1 != len(channels):
        raise ValueError
    depths = set(types.values())
    if not depths or not depths <= {0, 1, 2}:
        raise ValueError
    # Cycles stores a scalar or a four-component texture. Mixed types promote to float.
    size = 4 if len(depths) > 1 else (1, 2, 4)[next(iter(depths))]
    return right - x + 1, top - y + 1, size if len(types) == 1 else 4 * size


def inspect_image(data):
    """Return None for unsupported or incomplete metadata, never guess a size."""
    try:
        if data.startswith(PNG) and data[8:16] == b"\0\0\0\rIHDR":
            w, h, bits, mode, comp, filt, interlace, crc = struct.unpack_from(">IIBBBBBI", data, 16)
            if comp or filt or interlace > 1 or crc != zlib.crc32(data[12:29]):
                return None
            stride = png_stride(data, bits, mode)
            fmt = "png"
        elif data.startswith(b"\xff\xd8\xff"):
            w, h, stride = jpeg(data)
            fmt = "jpeg"
        elif len(data) >= 30 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
            w, h, stride = webp(data)
            fmt = "webp"
        elif data.startswith(EXR):
            w, h, stride = exr(data)
            fmt = "exr"
        else:
            return None
        if min(w, h) > 0 and max(w, h) <= 65536:
            return dict(format=fmt, width=w, height=h, bytes_per_pixel=stride, runtime_bytes=w*h*stride)
    except (IndexError, KeyError, ValueError, struct.error):
        return None

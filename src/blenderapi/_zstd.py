"""Bounded RFC 8878 reader for Python without compression.zstd.

Only standalone frames are supported. No external dictionary, shared library
or executable is loaded. All bit and symbol counts are bounded per block.
"""
import struct


def check(condition):
    if not condition:
        raise ValueError("Invalid Zstandard frame")


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def take(self, n):
        start = self.pos
        self.pos += n
        check(0 <= n and self.pos <= len(self.data))
        return self.data[start:self.pos]

    def number(self, n=1):
        return int.from_bytes(self.take(n), "little")

    def rest(self):
        return self.take(len(self.data) - self.pos)


class ReverseBits:
    """Sequence and Huffman streams end with a one-bit marker."""
    def __init__(self, data):
        check(data and data[-1])
        self.data = data
        self.left = (len(data) - 1) * 8 + data[-1].bit_length() - 1

    def read(self, width):
        check(self.left >= width)
        self.left -= width
        pos = self.left // 8
        word = int.from_bytes(self.data[pos:pos+5], "little")
        return (word >> (self.left % 8)) & ((1 << width) - 1)


def _table(counts, log):
    """Spread normalized counts and derive finite state entropy transitions."""
    size = 1 << log
    check(sum(map(abs, counts)) == size)
    symbols = [None] * size
    high = size
    for symbol, count in enumerate(counts):
        if count == -1:
            high -= 1
            symbols[high] = symbol
    pos = 0
    step = size // 2 + size // 8 + 3
    for symbol, count in enumerate(counts):
        for _ in range(count):
            symbols[pos] = symbol
            pos = (pos + step) % size
            while pos >= high:
                pos = (pos + step) % size
    next_state = list(map(abs, counts))
    table = []
    for symbol in symbols:
        state = next_state[symbol]
        bits = log + 1 - state.bit_length()
        table.append((symbol, bits, (state << bits) - size))
        next_state[symbol] += 1
    return log, table


def _distribution(reader, max_log, symbols):
    # Table descriptions alone read bits forwards, without byte alignment.
    pos = reader.pos * 8

    def read(width):
        nonlocal pos
        check(pos + width <= len(reader.data) * 8)
        word = int.from_bytes(reader.data[pos//8:pos//8 + 3], "little")
        value = (word >> (pos % 8)) & ((1 << width) - 1)
        pos += width
        return value

    log = read(4) + 5
    check(log <= max_log)
    remaining = 1 << log
    counts = []
    while remaining:
        check(len(counts) < symbols)
        width = (remaining + 1).bit_length()
        cutoff = (1 << width) - remaining - 2
        value = read(width - 1)
        if value >= cutoff and read(1):
            value += (1 << (width - 1)) - cutoff
        count = value - 1
        counts.append(count)
        remaining -= abs(count)
        if count == 0:
            while True:
                repeat = read(2)
                counts.extend([0] * repeat)
                check(len(counts) < symbols)
                if repeat < 3:
                    break
    reader.pos = (pos + 7) // 8
    return _table(counts, log)


def _prefix_table(reader):
    header = reader.number()
    if header >= 128:
        weights = []
        for pair in reader.take((header - 126) // 2):
            weights.extend([pair >> 4, pair & 15])
        weights = weights[:header - 127]
    else:
        encoded = Reader(reader.take(header))
        log, table = _distribution(encoded, 6, 12)
        bits = ReverseBits(encoded.rest())
        states = [bits.read(log), bits.read(log)]
        weights = []
        while True:
            check(len(weights) < 255)
            lane = len(weights) % 2
            symbol, width, base = table[states[lane]]
            weights.append(symbol)
            if bits.left < width:
                weights.append(table[states[1-lane]][0])
                break
            states[lane] = base + bits.read(width)
    check(len(weights) <= 255 and max(weights) <= 11)
    total = sum((1 << w) >> 1 for w in weights)
    depth = total.bit_length()
    missing = (1 << depth) - total
    check(0 < depth <= 11 and missing & (missing - 1) == 0)
    weights.append(missing.bit_length())
    table = []
    for weight, symbol in sorted((w, i) for i, w in enumerate(weights) if w):
        table.extend([(symbol, depth + 1 - weight)] * (1 << (weight - 1)))
    return depth, table


def _literals(reader, previous):
    tag = reader.number()
    kind, mode = tag & 3, tag >> 2 & 3
    if kind < 2:
        n = tag >> 3 if mode % 2 == 0 else (tag >> 4) + (reader.number((mode+1)//2) << 4)
        check(n <= 131072)
        return (reader.take(n) if not kind else reader.take(1) * n), previous
    width = (10, 10, 14, 18)[mode]
    sizes = (tag >> 4) + (reader.number((2*width - 4)//8) << 4)
    count = sizes & ((1 << width) - 1)
    check(count <= 131072)
    data = Reader(reader.take(sizes >> width))
    if kind == 2:
        previous = _prefix_table(data)
    check(previous)
    depth, table = previous
    lengths = [data.number(2) for _ in range(3)] if mode else []
    lengths.append(len(data.data) - data.pos - sum(lengths))
    decoded = bytearray()
    chunk = (count + 3) // 4
    for i, length in enumerate(lengths):
        bits = ReverseBits(data.take(length))
        amount = chunk if mode and i < 3 else count - len(decoded)
        check(amount >= 0)
        for _ in range(amount):
            width = min(bits.left, depth)
            symbol, used = table[bits.read(width) << (depth - width)]
            check(used <= width)
            bits.left += width - used
            decoded.append(symbol)
        check(not bits.left)
    return decoded, previous


# RFC 8878 tables 16 and 17, and predefined distributions in 3.1.1.3.2.2.
def _lengths(base, widths):
    result = []
    for width in widths:
        result.append((base, width))
        base += 1 << width
    return result


_LL = _lengths(0, [0]*16 + [1]*4 + [2, 2, 3, 3, 4] + list(range(6, 17)))
_ML = _lengths(3, [0]*32 + [1]*4 + [2, 2, 3, 3, 4, 4, 5] + list(range(7, 17)))
_DEFAULTS = (
    _table([4, 3] + [2]*11 + [1]*3 + [2]*9 + [3, 2] + [1]*5 + [-1]*4, 6),
    _table([1]*6 + [2]*3 + [1]*15 + [-1]*5, 5),
    _table([1, 4, 3] + [2]*6 + [1]*37 + [-1]*7, 6),
)


def _sequences(reader, tables):
    count = reader.number()
    if count == 0:
        check(not reader.rest())
        return
    if count == 255:
        count = reader.number(2) + 0x7f00
    elif count >= 128:
        count = (count - 128)*256 + reader.number()
    modes = reader.number()
    check(not modes & 3 and count <= 131072 // 3)
    for i, max_symbols in enumerate((36, 32, 53)):
        mode = modes >> (6 - 2*i) & 3
        if mode == 0:
            tables[i] = _DEFAULTS[i]
        elif mode == 1:
            symbol = reader.number()
            check(symbol < max_symbols)
            tables[i] = (0, [(symbol, 0, 0)])
        elif mode == 2:
            tables[i] = _distribution(reader, 8 if i == 1 else 9, max_symbols)
        else:
            check(tables[i])
    bits = ReverseBits(reader.rest())
    states = [bits.read(log) for log, _ in tables]
    for n in range(count):
        rows = [table[states[i]] for i, (_, table) in enumerate(tables)]
        ll, offset, ml = (row[0] for row in rows)
        distance = (1 << offset) + bits.read(offset)
        match = _ML[ml][0] + bits.read(_ML[ml][1])
        literals = _LL[ll][0] + bits.read(_LL[ll][1])
        yield literals, distance, match
        if n + 1 < count:
            for i in (0, 2, 1):
                _, width, base = rows[i]
                states[i] = base + bits.read(width)
    check(not bits.left)


def _frame(reader, output, limit):
    flags = reader.number()
    check(not flags & 8)
    single = bool(flags & 32)
    if not single:
        descriptor = reader.number()
        base = 1 << (10 + (descriptor >> 3))
        window = base + (descriptor & 7) * (base // 8)
        check(window <= limit)
    check(reader.number((0, 1, 2, 4)[flags & 3]) == 0)
    width = (int(single), 2, 4, 8)[flags >> 6]
    expected = reader.number(width) + (256 if width == 2 else 0)
    if single:
        window = expected
    start = len(output)
    check(start + expected <= limit)
    tables, prefix = [None]*3, None
    repeats = [1, 4, 8]
    while True:
        header = reader.number(3)
        kind, size = (header >> 1) & 3, header >> 3
        maximum = min(window, 131072)
        end = min(limit, len(output) + maximum)
        check(size <= maximum and kind != 3)
        if kind < 2:
            check(len(output) + size <= end)
            output.extend(reader.take(1) * size if kind else reader.take(size))
        else:
            block = Reader(reader.take(size))
            literals, prefix = _literals(block, prefix)
            pos = 0
            for count, offset, match in _sequences(block, tables):
                check(pos + count <= len(literals) and len(output) + count + match <= end)
                output.extend(literals[pos:pos+count])
                pos += count
                if offset > 3:
                    distance = offset - 3
                else:
                    index = offset - 1 + (count == 0)
                    distance = repeats.pop(index) if index < 3 else repeats[0] - 1
                repeats = [distance] + repeats[:2]
                check(0 < distance <= min(window, len(output) - start))
                origin = len(output) - distance
                pattern = output[origin:origin + match]
                output.extend((pattern * ((match + distance - 1) // distance))[:match])
            check(len(output) + len(literals) - pos <= end)
            output.extend(literals[pos:])
        if header & 1:
            break
    check(not width or len(output) - start == expected)
    if flags & 4:
        check(reader.number(4) == _checksum(memoryview(output)[start:]))


def decompress(data, limit):
    reader = Reader(data)
    output = bytearray()
    while reader.pos < len(data):
        magic = reader.number(4)
        if 0x184D2A50 <= magic <= 0x184D2A5F:
            reader.take(reader.number(4))
        else:
            check(magic == 0xFD2FB528)
            _frame(reader, output, limit)
    return bytes(output)


def _checksum(data):
    """Zstandard content checksum, the low 32 bits of XXH64 with seed zero."""
    mask = (1 << 64) - 1
    p1, p2, p3 = 11400714785074694791, 14029467366897019727, 1609587929392839161
    p4, p5 = 9650029242287828579, 2870177450012600261

    def rotate(x, n):
        x &= mask
        return ((x << n) | (x >> (64 - n))) & mask

    def mix(acc, word):
        return rotate(acc + word * p2, 31) * p1 & mask

    pos = 0
    if len(data) < 32:
        acc = p5
    else:
        lanes = [p1+p2, p2, 0, -p1]
        while pos + 32 <= len(data):
            lanes = list(map(mix, lanes, struct.unpack_from("<4Q", data, pos)))
            pos += 32
        acc = sum(map(rotate, lanes, (1, 7, 12, 18)))
        for lane in lanes:
            acc = ((acc ^ mix(0, lane)) * p1 + p4) & mask
    acc = (acc + len(data)) & mask
    while pos + 8 <= len(data):
        acc = (rotate(acc ^ mix(0, struct.unpack_from("<Q", data, pos)[0]), 27) * p1 + p4) & mask
        pos += 8
    if pos + 4 <= len(data):
        acc = (rotate(acc ^ (struct.unpack_from("<I", data, pos)[0] * p1), 23) * p2 + p3) & mask
        pos += 4
    for byte in data[pos:]:
        acc = rotate(acc ^ (byte * p5), 11) * p1 & mask
    acc = (acc ^ (acc >> 33)) * p2 & mask
    acc = (acc ^ (acc >> 29)) * p3 & mask
    return (acc ^ (acc >> 32)) & 0xffffffff

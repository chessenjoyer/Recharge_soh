"""Read selected 1-D fields of XJTU MATLAB v5 structs, skipping millions of timestamp strings."""
from io import BytesIO, BufferedReader, RawIOBase
import struct
import zlib
import numpy as np
from scipy.io import loadmat


class Inflate(RawIOBase):
    def __init__(self, source):
        self.source = source
        self.decoder = zlib.decompressobj()
        self.pending = b""

    def readable(self):
        return True

    def readinto(self, dest):
        while not self.decoder.eof:
            block = self.pending or self.source.read(65536)
            if not block:
                raise EOFError("Truncated compressed MAT variable")
            result = self.decoder.decompress(block, len(dest))
            self.pending = self.decoder.unconsumed_tail
            if result:
                dest[:len(result)] = result
                return len(result)
        return 0


def element(stream):
    kind, length = struct.unpack("<II", stream.read(8))
    if kind >> 16:
        return kind & 65535, struct.pack("<I", length)[:kind >> 16]
    data = stream.read((length + 7) & ~7)
    if len(data) < length:
        raise EOFError("Truncated MAT element")
    return kind, data[:length]


def read_cell(blob):
    file = BytesIO(blob)
    summary = loadmat(file, variable_names=["summary"], simplify_cells=True)["summary"]
    file.seek(128)
    kind, _ = struct.unpack("<II", file.read(8))
    if kind != 15:
        raise ValueError("Expected a compressed MATLAB v5 struct")
    stream = BufferedReader(Inflate(file), buffer_size=262144)
    kind, _ = struct.unpack("<II", stream.read(8))
    if kind != 14:
        raise ValueError("Expected data matrix")
    element(stream)
    _, dims = element(stream)
    count = int(np.prod(np.frombuffer(dims, "<i4")))
    if element(stream)[1] != b"data":
        raise ValueError("Unexpected MAT variable")
    width, = struct.unpack("<i", element(stream)[1])
    fields = element(stream)[1]
    names = [fields[i:i+width].rstrip(b"\0").decode() for i in range(0, len(fields), width)]
    selected = {"relative_time_min", "voltage_V", "current_A", "capacity_Ah", "description"}
    if not selected.issubset(names) or len(summary["discharge_capacity_Ah"]) != count:
        raise ValueError("Raw records and summary differ")

    def records():
        for _ in range(count):
            record = {}
            for name in names:
                kind, data = element(stream)
                if kind != 14:
                    raise ValueError("Unexpected MAT field")
                if name not in selected:
                    continue
                field = BytesIO(data)
                element(field)
                dims = np.frombuffer(element(field)[1], "<i4")
                element(field)
                kind, data = element(field)
                if name == "description":
                    if kind not in (16, 1, 2):
                        raise ValueError(f"Unexpected string type {kind}")
                    record[name] = data.decode()
                else:
                    dtype = {9: "<f8", 7: "<f4", 5: "<i4", 3: "<i2", 2: "u1", 1: "i1"}[kind]
                    arr = np.frombuffer(data, dtype)
                    if len(arr) != np.prod(dims):
                        raise ValueError("Invalid signal dimensions")
                    record[name] = arr
            yield record
    return records(), summary

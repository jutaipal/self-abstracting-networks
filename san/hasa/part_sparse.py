"""Deflated score calibration table, followed by an LS01 stream."""
import struct
import zlib
from .part_rule import predict
from .logit_stream import decode


def restore(blob,parts):
    size, = struct.unpack_from("<H",blob)
    rule = zlib.decompress(blob[2:2+size])
    return decode(blob[2+size:],predict(rule,parts))

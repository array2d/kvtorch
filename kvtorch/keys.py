"""Typed KVSpace segments. This layer has no PyTorch dependency."""

import re
import struct
from urllib.parse import unquote

_ESCAPE = re.compile(r"^@|[%\x00-\x1f\x7f]")


def segment(key):
    """Configuration maps use scalar keys. uint32 is reserved for sequence indexes."""
    if type(key) is str:
        if not key or "/" in key or "\0" in key:
            raise ValueError(key)
        return _ESCAPE.sub(lambda match: f"%{ord(match[0]):02X}", key)
    if type(key) is bool:
        return "@bool:true" if key else "@bool:false"
    if type(key) is int:
        return f"@int64:{key}"
    if type(key) is float:
        return "@float64.e11m52:0x" + struct.pack(">d", key).hex().upper()
    raise TypeError(type(key))


def map_key(text):
    # KVSpace.list supplies canonical strict text. Decode only after identifying the type.
    if not text.startswith("@"):
        return unquote(text, errors="strict")
    kind, value = text.split(":", 1)
    if kind == "@bool":
        return value == "true"
    if kind == "@int64":
        return int(value)
    if kind == "@float64.e11m52":
        return struct.unpack(">d", bytes.fromhex(value[2:]))[0]
    raise ValueError(f"unexpected map key type {kind}")


def field_path(name):
    """A dotted PyTorch field is a path. Only canonical numeric components index arrays."""
    parts = []
    for part in name.split("."):
        if part.isascii() and part.isdecimal() and (part == "0" or part[0] != "0"):
            parts.append("@uint32:" + part)
        else:
            parts.append(segment(part))
    return "/".join(parts)


def fields(space, root, prefix=()):
    for member in space.list(root):
        token = member.removesuffix("/")
        part = token[8:] if token.startswith("@uint32:") else map_key(token)
        if not isinstance(part, str) or "." in part:
            raise ValueError(root + member)
        path = root + member
        if member.endswith("/"):
            yield from fields(space, path, (*prefix, part))
        else:
            name = ".".join((*prefix, part))
            yield name, path

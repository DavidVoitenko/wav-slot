#!/usr/bin/env python3
"""Repack a Python source distribution with canonical tar and gzip metadata."""

import argparse
import gzip
import hashlib
import os
import tarfile
import tempfile
import zlib
from pathlib import Path


CHUNK_SIZE = 1024 * 1024
GZIP_HEADER = bytes.fromhex("1f8b08000000000002ff")
FILE_TYPES = {tarfile.REGTYPE, tarfile.AREGTYPE}
SAFE_MODE_BITS = 0o1777


def validated_members(archive):
    seen = {}
    for member in archive:
        parts = member.name.split("/")
        if (
            any(part in {"", ".", ".."} for part in parts)
            or "\\" in member.name
            or ":" in member.name
            or "\x00" in member.name
        ):
            raise ValueError(f"unsafe archive path {member.name!r}")
        if member.name in seen:
            raise ValueError(f"duplicate archive path {member.name!r}")
        if (
            member.type not in FILE_TYPES | {tarfile.DIRTYPE}
            or member.sparse is not None
            or member.size < 0
            or (member.isdir() and member.size != 0)
        ):
            raise ValueError(f"unsupported archive entry {member.name!r}")
        seen[member.name] = member.type
        yield member
    for name in seen:
        parts = name.split("/")
        for end in range(1, len(parts)):
            parent = "/".join(parts[:end])
            if seen.get(parent) in FILE_TYPES:
                raise ValueError(f"archive file {parent!r} is a parent of {name!r}")


def normalized_info(member):
    entry = tarfile.TarInfo(member.name)
    entry.type = member.type
    entry.size = member.size
    entry.mode = member.mode & SAFE_MODE_BITS
    entry.mtime = 0
    entry.uid = entry.gid = 0
    entry.uname = entry.gname = ""
    return entry


def write_normalized_tar(source, destination):
    with (
        tarfile.open(source, "r:gz") as original,
        tarfile.open(fileobj=destination, mode="w|", format=tarfile.PAX_FORMAT) as repacked,
    ):
        for member in validated_members(original):
            entry = normalized_info(member)
            if member.type in FILE_TYPES:
                with original.extractfile(member) as content:
                    repacked.addfile(entry, content)
            else:
                repacked.addfile(entry)


class DigestWriter:
    def __init__(self):
        self.digest = hashlib.sha256()

    def write(self, data):
        self.digest.update(data)
        return len(data)


def gzip_payload_digest(path):
    digest = hashlib.sha256()
    decoder = zlib.decompressobj(wbits=31)
    with path.open("rb") as stream:
        header = stream.read(len(GZIP_HEADER))
        if header != GZIP_HEADER:
            raise ValueError("gzip header contains noncanonical metadata")
        decoder.decompress(header)
        for compressed in iter(lambda: stream.read(CHUNK_SIZE), b""):
            while compressed:
                digest.update(decoder.decompress(compressed, CHUNK_SIZE))
                if decoder.unused_data:
                    raise ValueError("gzip stream contains trailing data")
                compressed = decoder.unconsumed_tail
    if not decoder.eof:
        raise ValueError("incomplete gzip stream")
    return digest.digest()


def check_archive(path):
    """Verify neutral headers and canonical tar padding, including raw PAX records."""
    digest = gzip_payload_digest(path)
    expected_tar = DigestWriter()
    write_normalized_tar(path, expected_tar)
    if digest != expected_tar.digest.digest():
        raise ValueError("tar headers or padding contain noncanonical data")


def manifest(path):
    entries = []
    with tarfile.open(path, "r:gz") as archive:
        for member in validated_members(archive):
            content_hash = None
            if member.type in FILE_TYPES:
                with archive.extractfile(member) as content:
                    content_hash = hashlib.file_digest(content, "sha256").hexdigest()
            entries.append(
                (member.name, member.type, member.mode & SAFE_MODE_BITS, member.size, content_hash)
            )
    return entries


def verify_repack(original, output):
    """Check that the repack preserved entries, safe modes, and file bytes."""
    check_archive(output)
    if manifest(original) != manifest(output):
        raise ValueError("repacked archive differs in its entries, modes, or file contents")


def repack(source, output):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            with gzip.GzipFile(
                filename="", mode="wb", fileobj=temporary, compresslevel=9, mtime=0
            ) as compressed:
                write_normalized_tar(source, compressed)
        verify_repack(source, temporary_path)
        os.replace(temporary_path, output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify an existing canonical archive")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.check == (args.output is not None):
        parser.error("provide either --check INPUT or INPUT OUTPUT")
    try:
        if args.check:
            check_archive(args.source)
        else:
            repack(args.source, args.output)
    except (OSError, EOFError, ValueError, tarfile.TarError, zlib.error) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()

"""Restore the clips listed in the manifests and check their checksums."""

import argparse
import bz2
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
import zipfile
import zlib


def fetch(url, byte_range=None):
    for i in range(4):
        try:
            req = Request(url, headers={"Range": byte_range} if byte_range else {})
            with urlopen(req, timeout=30) as r:
                if byte_range and r.status != 206:
                    raise OSError(f"Expected HTTP 206, got {r.status}")
                return r.read(), r.headers.get("Content-Range")
        except OSError:
            if i == 3:
                raise
            time.sleep(i + 1)


class ZipRange(io.RawIOBase):
    """Remote seekable file backed by a cached archive tail and HTTP ranges."""

    def __init__(self, url):
        self.url = url
        self.tail, bounds = fetch(url, "bytes=-1800000")
        self.size = int(bounds.rsplit("/", 1)[1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=0):
        self.pos = (0 if whence == 0 else self.pos if whence == 1 else self.size) + pos
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        size = min(self.size - self.pos if size < 0 else size, self.size - self.pos)
        if size <= 0:
            return b""
        at = self.pos
        self.pos += size
        head = self.size - len(self.tail)
        if at >= head:
            return self.tail[at - head : at - head + size]
        content, bounds = fetch(self.url, f"bytes={at}-{at+size-1}")
        if len(content) != size or not bounds.startswith(f"bytes {at}-{at+size-1}/"):
            raise OSError("Wrong range for ZIP metadata")
        return content


def run_ffmpeg(args, raw=None):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", *args],
        input=raw,
        check=True,
    )


def hash_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def exact_length(path):
    return int(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=duration_ts",
                "-of",
                "csv=p=0",
                str(path),
            ]
        ).strip()
    )


def get_member(url, zi):
    start, size = zi.header_offset, zi.compress_size
    body, h = fetch(url, f"bytes={start}-{start+size+511}")
    if not h.startswith(f"bytes {start}-") or body[:4] != b"PK\x03\x04":
        raise OSError(f"Wrong range for {zi.filename}")
    n, ex = struct.unpack_from("<HH", body, 26)
    at = 30 + n + ex
    raw = body[at : at + size]
    if zi.compress_type == 12:
        raw = bz2.decompress(raw)
    elif zi.compress_type == 8:
        raw = zlib.decompress(raw, -15)
    elif zi.compress_type != 0:
        raise ValueError(zi.compress_type)
    if len(raw) != zi.file_size or zlib.crc32(raw) != zi.CRC:
        raise OSError(f"CRC failure for {zi.filename}")
    return raw


def restore(data, workers, fma_limit=None, esc_limit=None):
    fma = json.loads((data / "fma_extra.json").read_text())[:fma_limit]
    esc = json.loads((data / "esc50.json").read_text())[:esc_limit]
    if fma:
        archive = fma[0]["archive_url"]
        with zipfile.ZipFile(ZipRange(archive)) as z:
            members = {row["member"]: z.getinfo(row["member"]) for row in fma}

    def one(arg):
        domain, r = arg
        dest = data / r["file"]
        if dest.exists() and hash_file(dest) == r["sha256"]:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.stem + ".download" + dest.suffix)
        try:
            if domain == "fma":
                raw = get_member(archive, members[r["member"]])
                extra_opts = ["-t", "30"]
            else:
                url = (
                    "https://raw.githubusercontent.com/karolpiczak/ESC-50/"
                    + r["revision"]
                    + "/audio/"
                    + r["filename"]
                )
                raw, _ = fetch(url)
                extra_opts = []
            run_ffmpeg(
                [
                    "-i",
                    "pipe:0",
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    *extra_opts,
                    "-map_metadata",
                    "-1",
                    "-y",
                    str(temp),
                ],
                raw,
            )
            if domain == "fma" and 479000 <= exact_length(temp) < 480000:
                stage = temp.with_name(temp.stem + ".padded.flac")
                run_ffmpeg(["-i", str(temp), "-af", "apad", "-t", "30", "-y", str(stage)])
                stage.replace(temp)
            if hash_file(temp) != r["sha256"]:
                raise ValueError(
                    f"FLAC SHA mismatch: {dest}. Use FFmpeg 7.1.5 and confirm source matches manifest."
                )
            temp.replace(dest)
        finally:
            if temp.exists():
                temp.unlink()

    items = [("fma", r) for r in fma] + [("esc", r) for r in esc]
    with ThreadPoolExecutor(workers) as p:
        for i, _ in enumerate(p.map(one, items), 1):
            if i % 50 == 0:
                print(i, "files verified", flush=True)
    print(len(items), "files restored and verified")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fma-limit", type=int)
    p.add_argument("--esc-limit", type=int)
    a = p.parse_args()
    restore(a.data, a.workers, a.fma_limit, a.esc_limit)

"""Extract selected published DISC sequences with bounded HTTP range requests."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from http.client import HTTPException
import io
from pathlib import Path
import re
import struct
import time
from urllib.request import Request, urlopen
import zipfile
import zlib

URL = "https://zenodo.org/records/21836653/files/uniform_7subj.zip?download=1"
ARCHIVE_SIZE = 63_762_142_837
TAIL_SIZE = 1_048_576
CHUNK_SIZE = 1_048_576
ACTIVITIES = ("HANDS", "RUNNING", "SITTING", "WALKING")
MAT_NAME = re.compile(r"uniform_7subj/raw_data/PERSON([1-7])/([A-Z]+)_\1_(\d+)\.mat")


class ArchiveTail(io.BytesIO):
    """Expose cached ZIP directory bytes at their original file offsets."""

    def __init__(self, data):
        super().__init__(data)
        self.offset = ARCHIVE_SIZE - len(data)

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.offset
        return super().seek(offset, whence) + self.offset

    def tell(self):
        return super().tell() + self.offset


def open_range(first, last):
    url = f"{URL}&range={first}-{last}"
    request = Request(url, headers={"Range": f"bytes={first}-{last}"})
    response = urlopen(request, timeout=25)
    if response.status != 206 or response.headers.get("Content-Range") != (
        f"bytes {first}-{last}/{ARCHIVE_SIZE}"
    ):
        response.close()
        raise ValueError(f"Unexpected response to byte range {first}-{last}")
    return response


def extract_member(source, entry, destination):
    """Decode one DEFLATE member and publish it only after size and CRC checks."""
    header = source.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        raise ValueError(f"Invalid ZIP member header for {entry.filename}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    name = source.read(name_len)
    extra = source.read(extra_len)
    if name.decode("utf-8") != entry.filename or len(extra) != extra_len:
        raise ValueError(f"Invalid local filename or extra field for {entry.filename}")
    if entry.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError(f"Unsupported compression for {entry.filename}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".mat.part")
    decoder = zlib.decompressobj(-15)
    remaining = entry.compress_size
    crc = written = 0
    try:
        with partial.open("wb") as output:
            while remaining:
                encoded = source.read(min(remaining, CHUNK_SIZE))
                if not encoded:
                    raise ValueError(f"Truncated download for {entry.filename}")
                remaining -= len(encoded)
                decoded = decoder.decompress(encoded)
                written += output.write(decoded)
                crc = zlib.crc32(decoded, crc)
            decoded = decoder.flush()
            written += output.write(decoded)
            crc = zlib.crc32(decoded, crc)
        if not decoder.eof or written != entry.file_size or crc != entry.CRC:
            raise ValueError(f"ZIP integrity check failed for {entry.filename}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def stage_member(entry, upper_bound, staged):
    staged.parent.mkdir(parents=True, exist_ok=True)
    member_size = upper_bound - entry.header_offset
    have = staged.stat().st_size if staged.exists() else 0
    if have > member_size:
        staged.unlink()
        have = 0
    if have == member_size:
        return
    first = entry.header_offset + have
    remaining = member_size - have
    with open_range(first, upper_bound - 1) as source, staged.open("ab") as output:
        while remaining:
            chunk = source.read(min(remaining, CHUNK_SIZE))
            if not chunk:
                raise OSError(f"Truncated byte range for {entry.filename}")
            output.write(chunk)
            remaining -= len(chunk)


def fetch_entry(entry, upper_bound, destination):
    staged = destination.with_suffix(".zip-member.part")
    if destination.is_file() and destination.stat().st_size == entry.file_size:
        with destination.open("rb") as existing:
            crc = 0
            while chunk := existing.read(CHUNK_SIZE):
                crc = zlib.crc32(chunk, crc)
        if crc == entry.CRC:
            staged.unlink(missing_ok=True)
            return
    for attempt in range(4):
        try:
            stage_member(entry, upper_bound, staged)
            try:
                with staged.open("rb") as source:
                    extract_member(source, entry, destination)
            except (ValueError, zlib.error):
                staged.unlink()
                raise
            staged.unlink()
            return
        except (OSError, HTTPException, ValueError, zlib.error):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--per-class", default=6, type=int)
    parser.add_argument("--workers", default=8, type=int)
    parser.add_argument("--tail", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    tail_path = args.tail or args.directory / "zip-directory.bin"
    if not tail_path.exists():
        with open_range(ARCHIVE_SIZE - TAIL_SIZE, ARCHIVE_SIZE - 1) as response:
            tail_path.write_bytes(response.read())
    with zipfile.ZipFile(ArchiveTail(tail_path.read_bytes())) as archive:
        by_offset = sorted(archive.infolist(), key=lambda item: item.header_offset)
        boundaries = {
            entry.header_offset: following.header_offset
            for entry, following in zip(by_offset, by_offset[1:])
        }
        boundaries[by_offset[-1].header_offset] = archive.start_dir
        candidates = [entry for entry in by_offset if MAT_NAME.fullmatch(entry.filename)]
    selected = []
    for label in ACTIVITIES:
        eligible = [
            entry for entry in candidates
            if MAT_NAME.fullmatch(entry.filename)[2] == label and entry.file_size >= 35_000_000
        ]
        eligible.sort(key=lambda item: (item.compress_size, item.filename))
        for i, entry in enumerate(eligible[:args.per_class]):
            match = MAT_NAME.fullmatch(entry.filename)
            split = ("train", "train", "valid", "test", "train", "test")[i % 6]
            selected.append((entry, split, label, match[1]))
    with (args.directory / "manifest.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "split", "activity", "subject", "bytes", "crc32"])
        for entry, split, label, subject in selected:
            writer.writerow([Path(entry.filename).name, split, label, subject,
                             entry.file_size, f"{entry.CRC:08x}"])
    compressed = sum(entry.compress_size for entry, *_ in selected)
    print(f"{len(selected)} sequences, {compressed / 1e9:.2f} GB of ZIP ranges", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_entry, entry, boundaries[entry.header_offset],
                        args.directory / "raw" / Path(entry.filename).name): entry
            for entry, *_ in selected
        }
        for future in as_completed(futures):
            future.result()
            print(f"Verified {Path(futures[future].filename).name}", flush=True)


if __name__ == "__main__":
    main()

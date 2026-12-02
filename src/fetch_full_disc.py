"""Download the four-activity CIR corpus from the published DISC archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from pathlib import Path
import sys
import time
import zipfile

from fetch_disc import ACTIVITIES, ArchiveTail, MAT_NAME, fetch_entry


def archive_inventory(tail):
    with zipfile.ZipFile(ArchiveTail(tail.read_bytes())) as archive:
        entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
        ends = [entry.header_offset for entry in entries[1:]] + [archive.start_dir]
        return [
            (entry, end)
            for entry, end in zip(entries, ends)
            if (match := MAT_NAME.fullmatch(entry.filename)) and match[2] in ACTIVITIES
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=18)
    args = parser.parse_args()
    root = args.directory
    entries = archive_inventory(root / "archive-index.bin")
    manifest = root / "archive-inventory.csv"
    pending_manifest = manifest.with_suffix(".tmp")
    with pending_manifest.open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow(("relative_file", "subject", "activity", "bytes", "compressed_bytes", "crc32"))
        for entry, _ in entries:
            match = MAT_NAME.fullmatch(entry.filename)
            name = Path(entry.filename)
            out.writerow((f"{name.parent.name}/{name.name}", match[1], match[2],
                          entry.file_size, entry.compress_size, f"{entry.CRC:08x}"))
    pending_manifest.replace(manifest)
    print(f"Corpus: {len(entries)} sequences, "
          f"{sum(x.compress_size for x, _ in entries) / 1e9:.3f} GB", flush=True)
    started = time.monotonic()
    count = 0
    failures = 0
    def destination(entry):
        name = Path(entry.filename)
        return root / "raw" / name.parent.name / name.name

    def fetch(entry, end):
        path = destination(entry)
        reused = path.exists() and path.stat().st_size == entry.file_size
        fetch_entry(entry, end, path)
        return reused

    # Verify the retained pilot first and interleave subjects/activities by prioritizing smaller transfers.
    entries.sort(key=lambda item: (not destination(item[0]).exists(), item[0].compress_size,
                                   item[0].filename))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(fetch, entry, end): entry for entry, end in entries}
        for job in as_completed(jobs):
            entry = jobs[job]
            try:
                reused = job.result()
            except Exception as error:
                print(f"FAILED {entry.filename}: {error}", flush=True)
                failures += 1
                continue
            count += 1
            print(f"{count}/{len(entries)} {'verified' if reused else 'downloaded'} "
                  f"{entry.filename} ({entry.file_size:,} bytes, "
                  f"{time.monotonic() - started:.0f}s)", flush=True)
    if failures:
        sys.exit(f"{failures} fetches failed. Existing valid files can be reused on restart.")


if __name__ == "__main__":
    main()

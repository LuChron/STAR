"""Fetch and verify the STAR authors' separate cross-room archive in byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time
from urllib.request import Request, build_opener, ProxyHandler
import zipfile

URL = "https://drive.usercontent.google.com/download?id=1ZNPg9XFOOnfPzi-IZH3hiux8WvO0YlZH&export=download&confirm=t"
SIZE = 418_075_640
BLOCK = 8 * 2**20


def download(part, lo, hi):
    if part.exists() and part.stat().st_size == hi - lo + 1:
        return part
    opener = build_opener(ProxyHandler({}))
    for attempt in range(5):
        try:
            temporary = part.with_suffix(".part")
            offset = temporary.stat().st_size if temporary.exists() else 0
            if offset < hi - lo + 1:
                request = Request(URL, headers={"Range": f"bytes={lo + offset}-{hi}"})
                with opener.open(request, timeout=30) as response:
                    wanted = f"bytes {lo + offset}-{hi}/{SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != wanted:
                        raise ValueError(f"Range not honored: {wanted}")
                    with temporary.open("ab") as output:
                        while block := response.read(2**18):
                            output.write(block)
            if temporary.stat().st_size != hi - lo + 1:
                raise ValueError(f"Truncated block {part.name}")
            temporary.replace(part)
            print(f"Verified {part.name}", flush=True)
            return part
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    root.mkdir(exist_ok=True, parents=True)
    final = root / "data_jstsp_2024.zip"
    if final.exists():
        with zipfile.ZipFile(final) as archive:
            if archive.testzip() is None:
                return
    chunk_dir = root / "ranges"
    chunk_dir.mkdir(exist_ok=True)
    jobs = [(chunk_dir / f"{lo:012d}.bin", lo, min(SIZE, lo + BLOCK) - 1)
            for lo in range(0, SIZE, BLOCK)]
    with ThreadPoolExecutor(max_workers=18) as pool:
        parts = list(pool.map(lambda job: download(*job), jobs))
    temporary = final.with_suffix(".assembling")
    with temporary.open("wb") as output:
        for part in parts:
            with part.open("rb") as raw:
                shutil.copyfileobj(raw, output, BLOCK)
    with zipfile.ZipFile(temporary) as archive:
        failed = archive.testzip()
        if failed is not None:
            raise ValueError(f"CRC failed: {failed}")
        print(f"Verified archive: {len(archive.namelist())} ZIP entries", flush=True)
    temporary.replace(final)


if __name__ == "__main__":
    main()

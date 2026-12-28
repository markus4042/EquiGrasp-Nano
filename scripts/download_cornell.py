"""Fast Selective Downloader for the Official Cornell Grasping Dataset (885 RGB-D Scenes).

Downloads ONLY `pcd*r.png`, `pcd*d.tiff`, and `pcd*cpos.txt` (~1.16 GB instead of 5.2 GB)
using parallel HTTP Range requests against the public Kaggle/GCS mirror.
"""

from __future__ import annotations

import concurrent.futures
import io
import os
import sys
import time
import urllib.request
import zipfile
import zlib
from pathlib import Path

SOURCE_URL = "https://www.kaggle.com/api/v1/datasets/download/oneoneliu/cornell-grasp"


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url = url
        self.size = size
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.pos + n - 1, self.size - 1)
        for attempt in range(4):
            try:
                rq = urllib.request.Request(
                    self.url,
                    headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={self.pos}-{end}"},
                )
                with urllib.request.urlopen(rq, timeout=30) as resp:
                    data = resp.read()
                self.pos += len(data)
                return data
            except Exception:
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Range read failed at {self.pos}-{end}")


def _extract_entry(final_url: str, info: zipfile.ZipInfo, out_root: Path) -> Tuple[str, int]:
    out_path = out_root / info.filename
    if out_path.exists() and out_path.stat().st_size == info.file_size:
        return info.filename, 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Read local header + compressed payload in a single Range request
    # Local header is 30 + fname_len + extra_len (generously fetch +256 bytes overhead)
    start = info.header_offset
    end = start + 30 + len(info.filename.encode("utf-8")) + 256 + info.compress_size
    for attempt in range(5):
        try:
            rq = urllib.request.Request(
                final_url,
                headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={start}-{end}"},
            )
            with urllib.request.urlopen(rq, timeout=60) as resp:
                raw = resp.read()
            # Parse local file header (signature PK\x03\x04)
            fname_len = int.from_bytes(raw[26:28], "little")
            extra_len = int.from_bytes(raw[28:30], "little")
            data_start = 30 + fname_len + extra_len
            comp_data = raw[data_start : data_start + info.compress_size]
            if info.compress_type == zipfile.ZIP_STORED:
                content = comp_data
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                content = zlib.decompress(comp_data, -zlib.MAX_WBITS)
            else:
                raise ValueError(f"Unsupported compression {info.compress_type}")
            out_path.write_bytes(content)
            return info.filename, len(content)
        except Exception as e:
            if attempt == 4:
                raise RuntimeError(f"Failed {info.filename}: {e}") from e
            time.sleep(1.0 * (attempt + 1))
    return info.filename, 0


def main() -> None:
    out_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"d:\LZH\RE1_google\datasets\cornell")
    out_root.mkdir(parents=True, exist_ok=True)

    print("Resolving direct download URL for Cornell Grasping Dataset...")
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-1"})
    with urllib.request.urlopen(req, timeout=25) as r:
        final_url = r.geturl()
        total = int(r.headers["Content-Range"].split("/")[-1])

    with zipfile.ZipFile(HTTPRangeFile(final_url, total)) as zf:
        infos = [
            info
            for info in zf.infolist()
            if info.filename.endswith(("r.png", "d.tiff", "cpos.txt"))
        ]

    print(f"Downloading {len(infos)} Cornell files (RGB + Depth + cpos) to {out_root} ...")
    t0 = time.perf_counter()
    done = 0
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_extract_entry, final_url, info, out_root) for info in infos]
        for fut in concurrent.futures.as_completed(futs):
            _, nbytes = fut.result()
            done += 1
            total_bytes += nbytes
            if done % 250 == 0 or done == len(infos):
                dt = time.perf_counter() - t0
                print(
                    f"  Progress: {done}/{len(infos)} files | {total_bytes/1e6:.1f} MB | {dt:.1f}s",
                    flush=True,
                )

    cpos_cnt = len(list(out_root.rglob("*cpos.txt")))
    print(f"DONE! Downloaded Cornell Grasping Dataset: {cpos_cnt} labeled RGB-D scenes in {out_root}")


if __name__ == "__main__":
    main()

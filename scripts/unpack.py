"""Unpack video parquet shards to .mp4 files, one shard at a time (each shard is a single 2 GB row group)."""
import glob, sys
from pathlib import Path
import pyarrow.parquet as pq
out = Path("data/videos"); out.mkdir(parents=True, exist_ok=True)
for f in sorted(glob.glob(sys.argv[1])):
    for b in pq.ParquetFile(f).iter_batches(batch_size=8, columns=["id", "video"]):
        for i, v in zip(b["id"], b["video"]):
            (out / f"{i.as_py()}.mp4").write_bytes(v.as_buffer())
    Path(f).unlink(); print(f, flush=True)
print("UNPACKED")

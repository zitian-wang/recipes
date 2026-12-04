# SPDX-License-Identifier: MIT
"""Lock an HF-indexed original checkpoint in place: per-tensor dtype/shape/sha256, no copy of weights.

The lock has the fields phase_acceptance.py and execute.py read from prepare_checkpoint.py's
checkpoint.lock.json (`tensors`, `safetensors_sha256`), for a checkpoint that stays split in shards.

Snapshot identity (`safetensors_sha256`) of a sharded checkpoint: the sha256 of the sha256sum-format
listing ("<sha256>  <file name>\\n") of model.safetensors.index.json and every shard it names, in byte
order of the file names. The same value is
    cd <model dir> && LC_ALL=C sha256sum model.safetensors.index.json <shards> | LC_ALL=C sort -k2 | sha256sum
so it changes when the index or any shard byte changes, and needs no copy of the weights.

Tensors of the multi-token-prediction head (`mtp.*`) are left out: the profiles run without MTP and
the RL-Kernel loader leaves them unread, so the actor policy never holds them. Shards are still hashed
whole, including any `mtp.*` bytes, because they belong to the snapshot.

Reads every shard once (about 149 GB for DeepSeek-V4-Flash); run it as its own step.
"""

import argparse
import concurrent.futures
import hashlib
import json
import re
import struct
from pathlib import Path

INDEX = "model.safetensors.index.json"
CHUNK = 8 * 1024**2


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot_identity(file_sha256):
    """sha256 of the sha256sum listing of {file name: sha256}, in byte order of the names."""
    listing = "".join(f"{digest}  {name}\n" for name, digest in sorted(file_sha256.items()))
    return hashlib.sha256(listing.encode()).hexdigest()


def hash_shard(path, indexed, wanted):
    """One sequential read: the whole-file sha256 and the sha256 of each tensor in `wanted`.

    `indexed` is every tensor the index assigns to this shard; the header must hold exactly those.
    """
    size = path.stat().st_size
    with path.open("rb") as f:
        prefix = f.read(8)
        (length,) = struct.unpack("<Q", prefix)
        raw = f.read(length)
        header = json.loads(raw)
        header.pop("__metadata__", None)
        if set(header) != set(indexed):
            raise ValueError(f"{path.name}: header and index disagree on {sorted(set(header) ^ set(indexed))[:5]}")
        start = 8 + length
        whole = hashlib.sha256(prefix + raw)
        spans = sorted((entry["data_offsets"][0], entry["data_offsets"][1], name) for name, entry in header.items())
        tensors, position = {}, 0
        for a, b, name in spans:
            if not position <= a <= b <= size - start:
                raise ValueError(f"{path.name}: invalid or overlapping offsets for {name}")
            for _ in _copy(f, a - position, whole):
                pass
            own = hashlib.sha256() if name in wanted else None
            for chunk in _copy(f, b - a, whole):
                if own:
                    own.update(chunk)
            position = b
            if own:
                entry = header[name]
                tensors[name] = dict(
                    shape=entry["shape"], dtype=entry["dtype"], bytes=b - a, sha256=own.hexdigest(),
                    source_absolute_offset=start + a,
                )  # fmt: skip
        for _ in _copy(f, size - start - position, whole):
            pass
    return dict(sha256=whole.hexdigest(), bytes=size), tensors


def _copy(f, count, digest):
    while count:
        chunk = f.read(min(CHUNK, count))
        if not chunk:
            raise EOFError(f.name)
        digest.update(chunk)
        count -= len(chunk)
        yield chunk


def lock(model_dir, output, *, workers=1):
    model_dir, output = Path(model_dir), Path(output)
    if output.exists():
        raise FileExistsError("never overwrite an earlier lock: " + str(output))
    config = json.loads((model_dir / "config.json").read_text())
    index = json.loads((model_dir / INDEX).read_text())
    layers = config["num_hidden_layers"]
    selected, excluded = {}, 0
    for name, shard in index["weight_map"].items():
        if name.startswith("mtp."):
            excluded += 1
            continue
        selected[name] = shard
    found = {int(m[1]) for m in (re.match(r"^layers\.(\d+)\.", n) for n in selected) if m}
    if found != set(range(layers)):
        raise ValueError(f"index layers {sorted(found)[:3]}.. differ from config num_hidden_layers={layers}")
    shards = sorted(set(index["weight_map"].values()))
    indexed = {s: {n for n, owner in index["weight_map"].items() if owner == s} for s in shards}
    wanted = {s: {n for n, owner in selected.items() if owner == s} for s in shards}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        hashed = pool.map(lambda s: hash_shard(model_dir / s, indexed[s], wanted[s]), shards)
        results = dict(zip(shards, hashed))
    tensors = {}
    for shard, (_, found_tensors) in results.items():
        for name, entry in found_tensors.items():
            layer = re.match(r"^layers\.(\d+)\.", name)
            tensors[name] = dict(
                shape=entry["shape"],
                dtype=entry["dtype"],
                bytes=entry["bytes"],
                sha256=entry["sha256"],
                layer=int(layer[1]) if layer else None,
                source_shard=shard,
                source_absolute_offset=entry["source_absolute_offset"],
                # Same rule as prepare_checkpoint.py; requires_grad is still audited at runtime.
                trainable_candidate=entry["dtype"] in ("BF16", "F32") and not name.endswith(".scale"),
            )
    files = {shard: info["sha256"] for shard, (info, _) in results.items()}
    files[INDEX] = sha(model_dir / INDEX)
    manifest = dict(
        schema_version=1,
        model_directory=str(model_dir),
        storage="original shards read in place; no copy, no conversion",
        original_layers=list(range(layers)),
        mtp_in_scope=False,
        excluded_mtp_tensors=excluded,
        index_sha256=files[INDEX],
        shards={shard: info for shard, (info, _) in results.items()},
        tensors={name: tensors[name] for name in sorted(tensors)},
        tensor_count=len(tensors),
        safetensors_sha256=snapshot_identity(files),
        snapshot_identity="sha256 of the sha256sum listing of the index and every shard, in byte order of the names",
        safetensors_bytes=sum(info["bytes"] for info, _ in results.values()),
        config_sha256=sha(model_dir / "config.json"),
        tokenizer_sha256={n: sha(model_dir / n) for n in ("tokenizer.json", "tokenizer_config.json")},
        gpu_validation="NOT_RUN",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps(manifest, indent=2) + "\n")
    pending.replace(output)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", type=Path, required=True, help="directory with the index, shards and config")
    ap.add_argument("--output", type=Path, required=True, help="lock file to create under the work dir")
    ap.add_argument("--workers", type=int, default=1, help="shards hashed in parallel")
    args = ap.parse_args()
    manifest = lock(args.model_dir, args.output, workers=args.workers)
    print("CHECKPOINT_LOCKED", args.output, manifest["safetensors_sha256"], flush=True)


if __name__ == "__main__":
    main()

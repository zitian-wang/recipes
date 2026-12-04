# SPDX-License-Identifier: MIT
"""Build from immutable clean commits and save exact source/image provenance."""

import argparse
import json
import shlex
import socket
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "models/deepseek-v4/rocm/seven-layer"
KFD_NODES = Path("/sys/class/kfd/kfd/topology/nodes")
# KFD gfx_target_version -> architecture, as the N1-N5 prepare script maps it
# (RL-Kernel examples/operators/dsv4_4l/prepare_dsv4_rocm_n1_n5.py gpu_arch()).
GFX_TARGETS = {90402: "gfx942", 90500: "gfx950"}


def output(argv):
    return subprocess.check_output(argv, text=True).strip()


def gpu_arch(nodes=KFD_NODES):
    """The one architecture of this host's GPUs, read from the KFD topology (no GPU work)."""
    found = set()
    for node in sorted(nodes.iterdir()):
        props = dict(line.split(" ", 1) for line in (node / "properties").read_text().splitlines())
        value = int(props.get("gfx_target_version", 0))
        if value:
            found.add(GFX_TARGETS.get(value, str(value)))
    if len(found) != 1 or not found <= set(GFX_TARGETS.values()):
        raise ValueError(f"expected one gfx942/gfx950 architecture on this host, found {sorted(found)}")
    return found.pop()


def lock_path(work, recipe_commit, node=None):
    """Runtime lock file; images are built per node, so a node name keeps each node's lock apart."""
    suffix = f"-{node}" if node else ""
    return work / "runtime" / f"runtime-{recipe_commit[:12]}{suffix}.lock.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument(
        "--sources",
        type=Path,
        default=BOOK / "sources.lock.json",
        help="pinned sources; must be a committed file under the recipe book, which the image copies",
    )
    ap.add_argument("--node", help="node name for the lock file name, for images built on several nodes")
    ap.add_argument("--docker", default="docker", help='docker command, e.g. "sudo -n DOCKER_CONFIG=/tmp/x docker"')
    args = ap.parse_args()
    if output(["git", "-C", str(ROOT), "status", "--porcelain"]):
        raise ValueError("commit recipe changes before rebuilding")
    sources = args.sources.resolve()
    sources.relative_to(BOOK)
    docker = shlex.split(args.docker)
    pins = json.loads(sources.read_text())
    recipe_commit = output(["git", "-C", str(ROOT), "rev-parse", "HEAD"])
    path = lock_path(args.work, recipe_commit, args.node)
    if path.exists():
        raise FileExistsError("retain prior build lock: " + str(path))
    arch = gpu_arch()
    tag = "rl-align/dsv4-seven-layer:actor-tp1-" + recipe_commit[:12]
    values = dict(
        BASE_IMAGE=pins["base_image"]["reference"],
        RLK_SHA=pins["kernel"]["commit"],
        RLK_TREE=pins["kernel"]["tree"],
        VERL_SHA=pins["verl"]["commit"],
        VERL_TREE=pins["verl"]["tree"],
        RECIPE_COMMIT=recipe_commit,
    )
    command = [*docker, "build", "--pull=false", "--file", str(BOOK / "Dockerfile"), "--tag", tag]
    for key, value in values.items():
        command += ["--build-arg", key + "=" + value]
    command.append(str(ROOT))
    subprocess.run(command, check=True)
    image_id = output([*docker, "image", "inspect", "--format={{.Id}}", tag])
    info = dict(
        image=tag,
        image_id=image_id,
        recipe_commit=recipe_commit,
        sources=pins,
        sources_file=str(sources.relative_to(ROOT)),
        build_command=command,
        gpu_arch=arch,
        hostname=socket.gethostname(),
        scope="Experimental actor-TP1 real scoring and native three-update phase execution; GPU acceptance pending; N5 EP4 experimental, GPU acceptance pending",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2) + "\n")
    print(path)


if __name__ == "__main__":
    main()

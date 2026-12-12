# SPDX-License-Identifier: MIT
"""Resource-gated revised N1-N5 fixed scoring and three-update phase execution.

N5 (EP4, experimental) is opt-in, runs after N1-N4 and never blocks them. Every actual phase
runs committed image code; one phase exits before another uses physical GPUs.

A multi-node profile (matrix.multi_node_profiles(), e.g. M4H) runs alone, driven from its first node:
one actor container per node joined by a static torch.distributed rendezvous, one rollout container per
engine (engines_per_node of them on each node) all at the same time, and the engines' generations merged
for the later phases.
"""

import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
import shlex
import socket
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from matrix import all_profiles, profiles
from matrix_report import summarize
from resource_policy import ResourceConflict, evaluate
from watch import snapshot

ROOT = Path(__file__).resolve().parents[2]
import sys

sys.path.insert(0, str(ROOT / "scripts"))
from node import allocation  # noqa: E402


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def resource_policy(root):
    path = root / "resource-policy-lock.json"
    return json.loads(path.read_text()) if path.exists() else None


# ---- nodes: profiles with `nodes` > 1 place containers on several hosts ----
#
# Single-node profiles (no `nodes` key) keep node=None everywhere: plain local `docker`, local
# observation, unchanged commands. A multi-node run is driven from its first node; every other
# node is reached as `ssh <alias> sudo -n docker ...` (ssh options as run.py remote()), and its
# GPU observation and allocation run there by importing this file from the same shared path.

def node_interface():
    """Cross-node NCCL/Gloo interface: the network interface that carries each node's IPv4 address.

    It is site-specific, so it comes from DSV4_NODE_INTERFACE and has no default.
    """
    name = os.environ.get("DSV4_NODE_INTERFACE")
    if not name:
        raise RuntimeError("set DSV4_NODE_INTERFACE to the network interface that carries the node IPv4 address")
    return name


SSH_OPTIONS = ("-o", "BatchMode=yes", "-o", "ConnectTimeout=20")
REMOTE_ENTRY = "import sys; sys.path.insert(0, sys.argv[1]); import execute; execute.node_entry(sys.argv[2], sys.argv[3])"
HERE = Path(__file__).resolve().parent


def node_count(profile):
    return profile.get("nodes", 1)


def engine_count(profile):
    return profile["rollout"].get("instances", 1)


def engines_per_node(profile):
    """Rollout engines on each node: the profile's instances spread evenly over its nodes (M4H 1, M4-2H 2)."""
    engines, nodes = engine_count(profile), node_count(profile)
    if engines % nodes:
        raise ValueError(f"{profile['id']}: {engines} rollout engines do not spread evenly over {nodes} nodes")
    return engines // nodes


def engine_rows(profile, active):
    """Allocation rows of each rollout engine: engine e runs on rows [e*tp, (e+1)*tp).

    verl phase_acceptance.py checks engine e against the same rows. Rows are node-major, so when every
    node's rows are exactly its engines' GPUs, engine e runs on node e // engines_per_node: M4H engine k
    on all 8 GPUs of node k, M4-2H engines 2k and 2k+1 on GPUs 0-3 and 4-7 of node k. A profile's
    rollout_engine_rank_map ([node, local GPU] per TP rank) must match the rows exactly.
    """
    engines, tp = engine_count(profile), profile["rollout"]["gpus"]
    groups = [active[e * tp : (e + 1) * tp] for e in range(engines)]
    if node_count(profile) == 1:
        return groups
    per_node = engines_per_node(profile)
    hosts = list(dict.fromkeys(r["node"] for r in active))
    if len(hosts) != node_count(profile) or any(
        sum(r["node"] == host for r in active) != per_node * tp for host in hosts
    ):
        raise ValueError(f"each node must hold exactly {per_node} rollout engines of {tp} GPUs")
    for e, rows in enumerate(groups):
        if {r["node"] for r in rows} != {hosts[e // per_node]}:
            raise ValueError(f"rollout engine {e} is not on node {e // per_node}")
    planned = profile.get("rollout_engine_rank_map")
    actual = [[[hosts.index(r["node"]), r["physical_gpu"]] for r in rows] for rows in groups]
    if planned is not None and actual != planned:
        raise ValueError(f"rollout engine GPUs {actual} differ from rollout_engine_rank_map {planned}")
    return groups


def node_of(row):
    """Where a multi-node allocation row lives; None for single-node rows (local, unchanged)."""
    if "node" not in row:
        return None
    return dict(
        name=row["node_alias"], hostname=row["node"], ip=row["node_ip"], local=row["node"] == socket.gethostname()
    )


def docker(node, *args):
    """A docker command on `node`: local `docker` for None or the executor's own node, else over ssh."""
    if node is None or node["local"]:
        return ["docker", *args]
    return ["ssh", *SSH_OPTIONS, "--", node["name"], shlex.join(["sudo", "-n", "docker", *args])]


def node_python(node_name, action, payload):
    """ssh command that runs node_entry(action, payload) on another node."""
    argv = ["python3", "-c", REMOTE_ENTRY, str(HERE), action, json.dumps(payload)]
    return ["ssh", *SSH_OPTIONS, "--", node_name, shlex.join(argv)]


def interface_ipv4(text):
    """IPv4 address from `ip -4 -o addr show <interface>` output (fields: index, name, inet, addr/prefix)."""
    addresses = [line.split()[3].split("/")[0] for line in text.splitlines() if " inet " in line]
    if len(addresses) != 1:
        raise RuntimeError(f"expected one IPv4 address on the node interface, found {addresses}")
    return addresses[0]


def identify_here(interface=None):
    interface = interface or node_interface()
    shown = subprocess.check_output(["ip", "-4", "-o", "addr", "show", interface], text=True)
    return dict(hostname=socket.gethostname(), ip=interface_ipv4(shown))


def allocate_here(gpus):
    """allocation() rows of this node plus the group ids docker needs for its devices."""
    rows = allocation(gpus)
    kfd_gid = os.stat("/dev/kfd").st_gid
    for row in rows:
        row.update(kfd_gid=kfd_gid, render_gid=os.stat(row["render_node"]).st_gid)
    return rows


def observe_here(gpus, policy, own_container=None):
    sample = snapshot(gpus)
    return sample, evaluate(sample, policy, own_container=own_container)


NODE_ACTIONS = dict(identify=identify_here, allocate=allocate_here, observe=observe_here)
NODE_RESULT, NODE_CONFLICT = "RLK_NODE_RESULT=", "RLK_NODE_CONFLICT="


def node_entry(action, payload):
    """Runs on the target node (see REMOTE_ENTRY); one marked result line, or a marked conflict."""
    try:
        result = NODE_ACTIONS[action](**json.loads(payload))
    except ResourceConflict as error:
        print(NODE_CONFLICT + json.dumps(str(error)), flush=True)
        raise SystemExit(3) from error
    print(NODE_RESULT + json.dumps(result), flush=True)


def parse_node_output(stdout, returncode, stderr=""):
    for line in stdout.splitlines():
        if line.startswith(NODE_CONFLICT):
            raise ResourceConflict(json.loads(line[len(NODE_CONFLICT) :]))
    results = [line for line in stdout.splitlines() if line.startswith(NODE_RESULT)]
    if returncode or len(results) != 1:
        raise RuntimeError(f"remote node action failed (exit {returncode}): {stderr[-2000:]}")
    return json.loads(results[0][len(NODE_RESULT) :])


def node_call(node, action, **payload):
    """NODE_ACTIONS[action] on `node`: in this process for the local node, else over ssh."""
    if node["local"]:
        return NODE_ACTIONS[action](**payload)
    done = subprocess.run(
        node_python(node["name"], action, payload), text=True, capture_output=True, timeout=120
    )
    return parse_node_output(done.stdout, done.returncode, done.stderr)


def identify_nodes(aliases):
    """Hostname and interface IP of each node, probed on the node itself; the first must be this host."""
    nodes = []
    for alias in aliases:
        found = node_call(dict(name=alias, local=False), "identify", interface=node_interface())
        nodes.append(dict(name=alias, local=found["hostname"] == socket.gethostname(), **found))
    if len({n["hostname"] for n in nodes}) != len(nodes):
        raise ValueError("node aliases must name distinct hosts")
    if not nodes[0]["local"]:
        raise ValueError(f"run the executor on the first node ({aliases[0]}); it hosts the rendezvous")
    return nodes


def allocate_nodes(nodes, gpus):
    """Node-major allocation rows (global rank order): node k's GPUs follow node k-1's."""
    rows = []
    for node in nodes:
        for row in node_call(node, "allocate", gpus=gpus):
            rows.append(dict(row, node=node["hostname"], node_alias=node["name"], node_ip=node["ip"]))
    return rows


def observe(root, gpus, *, own_container=None, node=None):
    errors = []
    for attempt in range(5):
        try:
            if node is None:
                sample = snapshot(gpus)
                receipt = evaluate(sample, resource_policy(root), own_container=own_container)
            else:
                sample, receipt = node_call(
                    node, "observe", gpus=gpus, policy=resource_policy(root), own_container=own_container
                )
                sample["node"] = node["hostname"]
            if errors:
                sample["bounded_observation_retries"] = errors
                write(
                    root / ("observation-retry-" + uuid4().hex[:8] + ".json"),
                    dict(errors=errors, final_sample=sample),
                )
            return sample, receipt
        except ResourceConflict:
            raise
        except (RuntimeError, OSError, subprocess.CalledProcessError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if attempt < 4:
                time.sleep(0.5)
    write(root / ("observation-failure-" + uuid4().hex[:8] + ".json"), dict(errors=errors))
    raise RuntimeError("resource observation did not stabilize after five bounded attempts: " + errors[-1])


UNSTABLE_OBSERVATION_LIMIT_SECONDS = 120


def instability_exceeded(first_unstable, now):
    return now - first_unstable > UNSTABLE_OBSERVATION_LIMIT_SECONDS


def stop_owned_container(cid, owner, timeout=15, node=None):
    """Stop only a live container with our exact label; --rm may have won the race."""
    inspected = subprocess.run(
        docker(node, "inspect", '--format={{index .Config.Labels "rl-align.seven-layer-N"}}', cid),
        text=True,
        capture_output=True,
    )
    if inspected.returncode:
        if "no such object" in inspected.stderr.lower():
            return
        raise RuntimeError("cannot verify own container identity: " + inspected.stderr)
    if inspected.stdout.strip() != owner:
        raise RuntimeError("refusing to stop a container whose ownership label differs")
    stopped = subprocess.run(docker(node, "stop", "--timeout", str(timeout), cid), text=True, capture_output=True)
    if stopped.returncode and "no such container" not in stopped.stderr.lower():
        raise RuntimeError("own container stop failed: " + stopped.stderr)


def wait_idle(root, gpus, node=None):
    while True:
        try:
            sample, receipt = observe(root, gpus, node=node)
            with (root / "gpu-samples.jsonl").open("a") as f:
                f.write(json.dumps(sample) + "\n")
            write(root / "latest-preflight.json", receipt)
            return
        except (RuntimeError, subprocess.CalledProcessError) as e:
            write(
                root / "resource-wait.json",
                dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(), reason=str(e)),
            )
            time.sleep(30)


def container_base(work, run, active, image, out, *, gpu=True, extra_env=(), model_dir=None):
    """`docker create` argv (run it on the GPUs' node via docker()); model_dir outside work is mounted read-only."""
    ray_logs = out / "ray-runtime"
    ray_logs.mkdir(parents=True, exist_ok=True)
    # Compile caches live in the shared work dir. Containers on different hosts writing the same
    # Triton cache at once can hit NFS "Stale file handle", so a multi-node row gets
    # its own cache per host; single-node commands are unchanged. Two engines on one host share that
    # host's cache like the ranks of one container do: Triton writes each entry into a uuid temp dir
    # and os.replace()s it (triton/runtime/cache.py FileCacheManager.put).
    cache = "/experiment/cache-N"
    if active and "node" in active[0]:
        cache += "/" + active[0]["node"]
    command = [
        "docker",
        "create",
        "--rm",
        "--init",
        "--label",
        "rl-align.seven-layer-N=" + run.name,
        "--network=host",
        "--ipc=private",
        "--shm-size=16g",
        "--mount",
        f"type=bind,source={work},target=/experiment",
        "--mount",
        f"type=bind,source={work}/models,target=/experiment/models,readonly",
        "--mount",
        f"type=bind,source={work}/data,target=/experiment/data,readonly",
        *(["--mount", f"type=bind,source={model_dir},target={model_dir},readonly"] if model_dir else []),
        "--mount",
        f"type=bind,source={out},target=/outputs",
        "--mount",
        f"type=bind,source={ray_logs},target=/tmp/rv4",
        "-e",
        "OMP_NUM_THREADS=4",
        "-e",
        f"HF_HOME={cache}/huggingface",
        "-e",
        f"TRITON_CACHE_DIR={cache}/triton",
        "-e",
        f"TORCH_EXTENSIONS_DIR={cache}/torch_extensions",
    ]
    for item in extra_env:
        command += ["-e", item]
    trace_pattern = os.environ.get("RLK_TRACE_AUDIT_PATTERN")
    if trace_pattern:
        command += ["-e", "RLK_TRACE_AUDIT_PATTERN=" + trace_pattern]
    # Diagnostic-only rollout row dump (off unless a diagnosis driver sets both).
    for name in ("RLK_ROUTED_ROWS_DUMP_DIR", "RLK_ROUTED_ROWS_DUMP_M"):
        if os.environ.get(name):
            command += ["-e", name + "=" + os.environ[name]]
    if gpu:
        command += [
            "--device=/dev/kfd",
            "--mount",
            "type=bind,source=/sys,target=/sys,readonly",
            "-e",
            "LD_PRELOAD=/opt/dsv4/lib/rlk-isolated-kfd.so",
            "-e",
            "RLK_ALLOWED_KFD_GPU_IDS=" + ",".join(str(r["kfd_gpu_id"]) for r in active),
            "-e",
            "HIP_VISIBLE_DEVICES=" + ",".join(map(str, range(len(active)))),
            "-e",
            "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, range(len(active)))),
            "-e",
            "VLLM_ENABLE_V1_MULTIPROCESSING=1",
            "-e",
            "VLLM_ROCM_USE_AITER=1",
        ]
        for row in active:
            command += ["--device=" + row["render_node"]]
        if all("render_gid" in r for r in active):
            # Multi-node rows carry the group ids observed on their own node (allocate_here).
            gids = {*[r["kfd_gid"] for r in active], *[r["render_gid"] for r in active]}
        else:
            gids = {os.stat("/dev/kfd").st_gid, *[os.stat(r["render_node"]).st_gid for r in active]}
        for gid in sorted(gids):
            command += ["--group-add", str(gid)]
    else:
        command += ["-e", "HIP_VISIBLE_DEVICES=", "-e", "CUDA_VISIBLE_DEVICES="]
    for override in SOURCE_OVERRIDES:
        command += ["--mount", f"type=bind,source={override['path']},target=/opt/dsv4/{override['name']},readonly"]
    if SOURCE_OVERRIDES:
        # The runtime records each checkout's commit with git (verl rl_kernel/runtime.py process_identity);
        # the mounted checkout is owned by the host user, not the container's root.
        command += ["-e", "GIT_CONFIG_COUNT=1", "-e", "GIT_CONFIG_KEY_0=safe.directory", "-e", "GIT_CONFIG_VALUE_0=*"]
    return command + ["--entrypoint", "/opt/dsv4-venv/bin/python", node_image(image, active)]


def node_image(image, active=()):
    """The image ID for a container: one ID for a single-node run, else the ID of the rows' node.

    A multi-node run passes {hostname: image ID}: images are built on each node and their IDs differ
    (docker save exports no layers on these daemons), so each node runs its own equivalent build.
    Containers without GPU rows (verifiers) run on this host.
    """
    if not isinstance(image, dict):
        return image
    return image[active[0]["node"] if active else socket.gethostname()]


# Development only: replace the image's RL-Kernel / verl checkout with a clean local git checkout,
# mounted read-only at the same path. Every override is recorded in provenance.json with its commit
# and tree, so results name the code that actually ran.
SOURCE_OVERRIDES = []


def source_override(spec):
    name, _, path = spec.partition("=")
    if name not in ("RL-Kernel", "verl") or not path:
        raise ValueError("--source-override expects RL-Kernel=<path> or verl=<path>")
    path = Path(path).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    if not (path / ".git").is_dir():
        raise ValueError(f"source override {path} must be a standalone clone (its .git is mounted with it)")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"source override {path} has uncommitted changes")
    return dict(name=name, path=str(path), commit=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}"))


def mapped(work, path):
    return "/experiment/" + str(Path(path).resolve().relative_to(work))


def actor_nproc(profile):
    return profile["actor"]["gpus"]


SEVEN_LAYER_MODEL = "models/DeepSeek-V4-Flash-7L"


def model_path(profile):
    """Model directory inside containers: the profile's own (mounted at its host path) or the 7-layer copy."""
    return profile["model"]["directory"] if "model" in profile else "/experiment/" + SEVEN_LAYER_MODEL


def model_lock(work, profile):
    """(host path, container path) of the profile's checkpoint lock."""
    if "model" in profile:
        path = work / profile["model"]["lock"]
        return path, mapped(work, path)
    path = SEVEN_LAYER_MODEL + "/checkpoint.lock.json"
    return work / path, "/experiment/" + path


def omits_frozen(profile):
    """Actor phase checkpoints leave the frozen original quantized tensors out; restores load them from
    the original checkpoint and check them against its lock (verl phase_checkpoint.py OMIT_FROZEN)."""
    value = profile.get("actor_checkpoint_omit_frozen", False)
    if type(value) is not bool:
        raise ValueError("actor_checkpoint_omit_frozen must be a boolean")
    return value


def snapshot_sha256(work, profile):
    return json.loads(model_lock(work, profile)[0].read_text())["safetensors_sha256"]


def pp_split(profile):
    """RLK_DSV4_PP_SPLIT ("n0,n1,..."; RL-Kernel native_pipeline.py pp2_split) from contiguous actor_pp_layers.

    RL-Kernel has default splits only for 4 and 7 layers, so profiles with their own model set it.
    """
    stages = profile["actor_pp_layers"]
    if [x for s in stages for x in s] != profile["original_layers"]:
        raise ValueError("actor_pp_layers must split the original layers contiguously")
    return ",".join(str(len(s)) for s in stages)


def phase_parts(
    work, run, active, image, profile, action, out, role,
    *, port=None, version=0, policy=None, batch=None, resume=None, checkpoint=None,
):  # fmt: skip
    """The containers of one phase, as dicts (node, rows, out, suffix, command).

    Actor: one container per node; node k runs torch.distributed.run with node_rank k over its rows
    (rows are node-major, PP outermost, so node k holds stage k). Rollout: one container per engine
    on its engine_rows(), each writing to its own out/engine-e and seeing only its own GPUs. Engines
    that share a node get their vLLM, torch.distributed and Ray GCS/worker ports from the kernel (bind
    to port 0); Ray's fixed dashboard-agent HTTP port 52365 can clash, which the Ray 2.60 agent logs and
    survives (ray/dashboard/agent.py). Each engine's Ray temp dir is under its own out/engine-e/ray-runtime.
    A single-node profile gives the one unchanged container.
    """
    if role == "actor":
        nodes = node_count(profile)
        per = len(active) // nodes
        groups = [(active[k * per : (k + 1) * per], out, "" if nodes == 1 else f"-node-{k}", k) for k in range(nodes)]
    else:
        engines = engine_count(profile)
        groups = [
            (rows, out if engines == 1 else out / f"engine-{e}", "", e)
            for e, rows in enumerate(engine_rows(profile, active))
        ]
    own_model = profile["model"]["directory"] if "model" in profile else None
    parts = []
    for rows, part_out, suffix, index in groups:
        if len({r.get("node") for r in rows}) != 1:
            raise ValueError("the GPUs of one container must sit on one node")
        extra_env = ()
        if role == "actor":
            extra_env = ACTOR_ALLOCATOR_ENV
            if node_count(profile) > 1:
                extra_env += (f"NCCL_SOCKET_IFNAME={node_interface()}", f"GLOO_SOCKET_IFNAME={node_interface()}")
            if own_model:
                extra_env += ("RLK_DSV4_PP_SPLIT=" + pp_split(profile),)
        command = container_base(work, run, rows, image, part_out, extra_env=extra_env, model_dir=own_model)
        if role == "actor":
            # Hostname "10" is interpreted as numeric IPv4 0.0.0.10 by c10d's
            # dynamic bootstrap store. An explicit single-node loopback rendezvous
            # avoids advertising that hostname; no framework source patch is needed.
            # Across nodes the static rendezvous listens on node 0's NODE_INTERFACE address.
            single = node_count(profile) == 1
            command += [
                "-m",
                "torch.distributed.run",
                "--rdzv_backend=static",
                f"--nnodes={node_count(profile)}",
                f"--node_rank={index}",
                "--master_addr=" + ("127.0.0.1" if single else active[0]["node_ip"]),
                "--master_port=" + str(port),
                "--nproc_per_node=" + str(actor_nproc(profile) if single else len(rows)),
            ]
        command += [
            "-m",
            "verl.experimental.rl_kernel.phase_runtime",
            action,
            "--profile",
            mapped(work, work / f"profiles/{profile['id']}.json"),
            "--model",
            model_path(profile),
            "--suite",
            "/experiment/evidence/fixed-input-suite.json",
            "--snapshot-sha256",
            snapshot_sha256(work, profile),
            "--version",
            str(version),
            "--output",
            "/outputs",
            "--provenance",
            mapped(work, run / "provenance.json"),
        ]
        for flag, value in [
            ("--policy", policy),
            ("--batch", batch),
            ("--resume", resume),
            ("--next-checkpoint", checkpoint),
        ]:
            if value is not None:
                command += [flag, mapped(work, value)]
        if action in ("actor-update", "actor-audit") and omits_frozen(profile):
            command += ["--model-lock", model_lock(work, profile)[1]]
        if role == "rollout" and engine_count(profile) > 1:
            command += ["--engine-index", str(index)]
        node = node_of(rows[0])
        parts.append(dict(node=node, rows=rows, out=part_out, suffix=suffix, command=docker(node, *command[1:])))
    return parts


def compare_actor_scores(first, second):
    """Raw-byte comparison of two actor-score dirs' sample-*.f32; topology metadata is not compared."""
    a = {p.name: p for p in Path(first).glob("sample-*.f32")}
    b = {p.name: p for p in Path(second).glob("sample-*.f32")}
    common = sorted(set(a) & set(b))
    differing = [n for n in common if a[n].read_bytes() != b[n].read_bytes()]
    missing = sorted(set(a) ^ set(b))
    return dict(
        expected=len(set(a) | set(b)),
        compared=len(common),
        mismatch=len(differing) + len(missing),
        differing=differing,
        missing=missing,
    )


# Per-dataset phase wall-clock limit; DAPO-Math-17k phases legitimately run longer than copy-task ones.
DEFAULT_PHASE_TIMEOUT_SECONDS = 7200
ACTOR_ALLOCATOR_ENV = (
    "PYTORCH_HIP_ALLOC_CONF=expandable_segments:True",
    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
)
TARGET_DATASETS = (
    "dapo",
    "lcc",
    "lccsmoke",
)  # lccsmoke is a diagnostic feasibility set, never part of the formal matrix
PHASE_TIMEOUT_SECONDS = {
    "copy": 7200,
    "dapo": 8 * 3600,
    "lcc": 8 * 3600,
    "lccsmoke": DEFAULT_PHASE_TIMEOUT_SECONDS,
    None: DEFAULT_PHASE_TIMEOUT_SECONDS,
}


def launch(
    work,
    run,
    rows,
    image,
    profile,
    action,
    out,
    *,
    version=0,
    policy=None,
    batch=None,
    resume=None,
    checkpoint=None,
    timeout_seconds=DEFAULT_PHASE_TIMEOUT_SECONDS,
):
    out.mkdir(parents=True, exist_ok=False)
    role = "actor" if action.startswith("actor") else "rollout"
    # A rollout phase runs every engine at once, each on its own profile["rollout"]["gpus"].
    needed = profile[role]["gpus"] * (engine_count(profile) if role == "rollout" else 1)
    active = rows[:needed]
    gpus = [r["physical_gpu"] for r in active]
    if len(active) != needed:
        raise ValueError("selected physical GPU pool cannot satisfy unchanged target topology")
    phase_state = dict(
        group=profile["id"],
        action=action,
        version=version,
        image_id=image,
        physical_gpus=gpus,
        output=str(out),
        status="WAITING_FOR_SELECTED_DEVICES",
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    )
    if node_count(profile) > 1:
        phase_state["nodes"] = [r["node"] for r in active]
    write(run / "current-phase.json", phase_state)
    retries = 0
    while True:
        port = None
        if role == "actor":
            port = free_loopback_port() if node_count(profile) == 1 else free_port(active[0]["node_ip"])
        record = _launch_once(
            work, run, rows, image, profile, action, out, role, active, gpus, phase_state,
            port, retries, version, policy, batch, resume, checkpoint, timeout_seconds,
        )  # fmt: skip
        code = record["returncode"]
        if not code:
            if action == "rollout-generate" and engine_count(profile) > 1:
                merge_generation(out, [out / f"engine-{e}" for e in range(engine_count(profile))])
            return record
        logs = sorted(out.glob("driver*.log")) + sorted(out.glob("engine-*/driver.log"))
        log_text = "".join(path.read_text(errors="replace") for path in logs)
        if role == "actor" and is_rendezvous_port_race(log_text) and retries < RDZV_MAX_RETRIES - 1:
            # Port was taken between probe and container start; keep evidence, retry on a new port.
            retries += 1
            kept = out.with_name(out.name + f".rdzv-attempt-{retries}")
            out.rename(kept)
            write(
                kept / "rendezvous-retry.json",
                dict(
                    time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    port=port,
                    returncode=code,
                    reason="EADDRINUSE at c10d rendezvous",
                ),
            )
            out.mkdir(parents=True, exist_ok=False)
            continue
        if any(
            token in log_text
            for token in ["DistBackendError", "ncclSystemError", "ncclUnhandled", "NCCL error", "RCCL error"]
        ):
            raise ResourceConflict(
                "distributed communication error; stop this experiment and retain evidence"
            )
        raise RuntimeError(f"{profile['id']} {action} exited {code}; see {out}/driver.log")


def free_loopback_port():
    with socket.socket() as rendezvous:
        rendezvous.bind(("127.0.0.1", 0))
        return rendezvous.getsockname()[1]


def free_port(address):
    """A port free on `address` (the first node's interface IP, which the multi-node rendezvous listens on)."""
    with socket.socket() as rendezvous:
        rendezvous.bind((address, 0))
        return rendezvous.getsockname()[1]


RDZV_MAX_RETRIES = 3


def is_rendezvous_port_race(log_text):
    # c10d TCPStore bind failure: port stolen by another host-network process.
    return "EADDRINUSE" in log_text and ("DistNetworkError" in log_text or "failed to listen" in log_text)


def discard_created(parts, cids, owner):
    """Remove containers this phase created but never started (`--rm` acts only after a run)."""
    for part, cid in zip(parts, cids):
        label = subprocess.run(
            docker(part["node"], "inspect", '--format={{index .Config.Labels "rl-align.seven-layer-N"}}', cid),
            text=True,
            capture_output=True,
        )
        if not label.returncode and label.stdout.strip() == owner:
            subprocess.run(docker(part["node"], "rm", cid), text=True, capture_output=True)


def _launch_once(
    work, run, rows, image, profile, action, out, role, active, gpus, phase_state,
    port, retries, version, policy, batch, resume, checkpoint, timeout_seconds,
):  # fmt: skip
    def idle(part):
        part_gpus = [r["physical_gpu"] for r in part["rows"]]
        if part["node"] is None:
            wait_idle(run, part_gpus)
        else:
            wait_idle(run, part_gpus, node=part["node"])

    def stop_all(cids, **kw):
        for part, cid in zip(parts, cids):
            stop_owned_container(cid, run.name, node=part["node"], **kw)

    # Actor phases allocate 10 GiB sparse-attention backward workspaces between many smaller
    # tensors; expandable segments keep the caching allocator from stranding them (allocator
    # placement only, no numerical effect). See phase_parts for ACTOR_ALLOCATOR_ENV.
    parts = phase_parts(
        work, run, active, image, profile, action, out, role, port=port, version=version,
        policy=policy, batch=batch, resume=resume, checkpoint=checkpoint,
    )  # fmt: skip
    for part in parts:
        idle(part)
    cids = []
    try:
        for part in parts:
            write(part["out"] / f"command{part['suffix']}.json", part["command"])
            cid = subprocess.check_output(part["command"], text=True).strip()
            cids.append(cid)
            write(
                part["out"] / f"container{part['suffix']}.json",
                dict(container_id=cid, action=action, version=version, profile=profile),
            )
        # Creating a container is not a reservation; guard again immediately at actual start.
        for part in parts:
            idle(part)
    except BaseException:
        discard_created(parts, cids, run.name)
        raise
    if len(parts) == 1:
        phase_state.update(
            status="RUNNING", container_id=cids[0], timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
        )
    else:
        phase_state.update(
            status="RUNNING",
            container_ids=cids,
            timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        )
    write(run / "current-phase.json", phase_state)
    began = time.monotonic()
    next_sample = 0.0
    first_unstable = None
    with contextlib.ExitStack() as logs:
        procs = []
        for part, cid in zip(parts, cids):
            log = logs.enter_context((part["out"] / f"driver{part['suffix']}.log").open("w"))
            procs.append(
                subprocess.Popen(docker(part["node"], "start", "-a", cid), stdout=log, stderr=subprocess.STDOUT)
            )
        while any(proc.poll() is None for proc in procs):
            time.sleep(1)
            elapsed = time.monotonic() - began
            if elapsed > timeout_seconds:
                stop_all(cids, timeout=30)
                raise TimeoutError(
                    f"own phase exceeded {timeout_seconds}s timeout; retained logs and checkpoints"
                )
            if len(procs) > 1 and any(proc.poll() not in (None, 0) for proc in procs):
                # A failed container leaves its peers waiting on collectives; stop them too.
                stop_all(cids)
                for proc in procs:
                    proc.wait()
                break
            if elapsed >= next_sample:
                next_sample = elapsed + 5
                try:
                    for part, cid in zip(parts, cids):
                        part_gpus = [r["physical_gpu"] for r in part["rows"]]
                        sample, _ = observe(run, part_gpus, own_container=cid, node=part["node"])
                        with (run / "gpu-samples.jsonl").open("a") as f:
                            f.write(json.dumps(sample) + "\n")
                    first_unstable = None
                except Exception as error:
                    now = time.monotonic()
                    unstable = isinstance(
                        error, (RuntimeError, OSError, subprocess.CalledProcessError)
                    ) and not isinstance(error, ResourceConflict)
                    if unstable:
                        if first_unstable is None:
                            first_unstable = now
                        stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
                        with (out / "observation-instability.jsonl").open("a") as f:
                            f.write(json.dumps(dict(time=stamp, elapsed=elapsed, error=str(error))) + "\n")
                        if not instability_exceeded(first_unstable, now):
                            continue
                        error = RuntimeError(
                            f"observation unstable continuously for {now - first_unstable:.0f}s "
                            f"(limit {UNSTABLE_OBSERVATION_LIMIT_SECONDS}s): {error}"
                        )
                    conflict = dict(error=str(error), container_id=cids[0])
                    if len(cids) > 1:
                        conflict = dict(error=str(error), container_ids=cids)
                    write(out / "external-conflict.json", conflict)
                    stop_all(cids)
                    for proc in procs:
                        proc.wait()
                    if unstable:
                        raise error
                    raise
        codes = [proc.returncode for proc in procs]
        code = next((c for c in codes if c), 0)
    record = dict(
        action=action,
        version=version,
        container_id=cids[0],
        returncode=code,
        seconds=time.monotonic() - began,
        active_gpus=len(active),
        selected_physical_gpus=gpus,
        selected_pool_gpus=len(rows),
        machine_gpus=8,
        status="EXECUTED" if code == 0 else "FAIL",
        rendezvous_retries=retries,
        timeout_seconds=timeout_seconds,
    )
    if len(parts) > 1:
        del record["container_id"]
        record["containers"] = [
            dict(node=part["rows"][0].get("node"), output=str(part["out"]), container_id=cid, returncode=c)
            for part, cid, c in zip(parts, cids, codes)
        ]
    write(out / "execution.json", record)
    write(run / "current-phase.json", dict(phase_state, **record))
    return record


def verify(
    work, run, image, profile, actor, rollout, policy, out, *, suite=None, engine_index=None,
    output="verification.json",
):  # fmt: skip
    command = container_base(work, run, [], image, out, gpu=False)
    command += [
        "-m",
        "verl.experimental.rl_kernel.phase_acceptance",
        "--profile",
        mapped(work, work / f"profiles/{profile['id']}.json"),
        "--allocation",
        mapped(work, run / "allocation.json"),
        "--actor",
        mapped(work, actor),
        "--rollout",
        mapped(work, rollout),
        "--policy",
        mapped(work, policy),
        "--model-lock",
        model_lock(work, profile)[1],
        "--suite",
        mapped(work, suite or work / "evidence/fixed-input-suite.json"),
        "--snapshot-sha256",
        snapshot_sha256(work, profile),
        "--output",
        "/outputs/" + output,
    ]
    if engine_index is not None:
        command += ["--engine-index", str(engine_index)]
    cid = subprocess.check_output(command, text=True).strip()
    log_name = "verifier.log" if engine_index is None else f"verifier-engine-{engine_index}.log"
    with (out / log_name).open("w") as log:
        result = subprocess.run(["docker", "start", "-a", cid], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError("independent verifier failed: " + str(out / output))
    return json.loads((out / output).read_text())


def verify_engines(work, run, image, profile, actor, rollout, policy, out, *, suite=None, merged=False):
    """verify() once per rollout engine; one engine keeps the single unchanged call.

    Engine e's evidence is rollout/engine-e. For a merged generation (merged=True) the actor scored the
    merged suite, so engine e is checked through rollout/verify-engine-e: its own placement and weight
    readback with the merged scores (verification_view). verification.json then holds every engine's
    result. Fixed-suite token counts are summed over engines (each engine scored the whole suite);
    merged-generation views all compare the same merged suite, so its tokens are counted once.
    """
    engines = engine_count(profile)
    if engines == 1:
        return verify(work, run, image, profile, actor, rollout, policy, out, suite=suite)
    results = []
    for e in range(engines):
        evidence = verification_view(rollout, e) if merged else rollout / f"engine-{e}"
        results.append(
            verify(
                work, run, image, profile, actor, evidence, policy, out, suite=suite, engine_index=e,
                output=f"verification-engine-{e}.json",
            )  # fmt: skip
        )
    combined = combine_verifications(results, merged=merged)
    write(out / "verification.json", combined)
    return combined


def combine_verifications(results, *, merged=False):
    status = "PASS" if all(r["status"] == "PASS" for r in results) else "FAIL"
    if merged:
        # Every view compared the same merged suite (one sample set, each sample scored by the engine
        # that generated it); summing would count each token once per engine.
        counts = {(r["expected_tokens"], r["compared_tokens"], r["mismatch_count"]) for r in results}
        if len(counts) != 1:
            raise RuntimeError(f"merged-suite verification views disagree: {sorted(counts)}")
        (expected, compared, mismatches), = counts
        return dict(
            status=status,
            scope="merged generation: each engine's placement and readback verified; the merged suite's tokens counted once",
            rank_and_weight_readback="PASS" if all(r.get("rank_and_weight_readback") == "PASS" for r in results) else "FAIL",
            expected_tokens=expected,
            compared_tokens=compared,
            mismatch_count=mismatches,
            mean_abs_diff=max(r["mean_abs_diff"] for r in results),
            max_abs_diff=max(r["max_abs_diff"] for r in results),
            engines=results,
        )
    return dict(
        status=status,
        scope="every rollout engine verified separately; token counts summed over engines",
        rank_and_weight_readback="PASS" if all(r.get("rank_and_weight_readback") == "PASS" for r in results) else "FAIL",
        expected_tokens=sum(r["expected_tokens"] for r in results),
        compared_tokens=sum(r["compared_tokens"] for r in results),
        mismatch_count=sum(r["mismatch_count"] for r in results),
        mean_abs_diff=max(r["mean_abs_diff"] for r in results),
        max_abs_diff=max(r["max_abs_diff"] for r in results),
        engines=results,
    )


# ---- several rollout engines: merge their generations in global sample order ----

ENGINE_EVIDENCE = ("rollout-ranks.json", "policy-raw-readback.json", "readback")


def merge_generation(out, engine_dirs):
    """Merge per-engine generations into out/ as one engine would have written them.

    Engine e generated the global samples j with (j // samples_per_prompt) % engines == e (verl
    phase_runtime.py rollout_phase) and wrote them, in increasing j, to its generated-batch.json,
    generated-suite.json and scores.json (sample-<local>.f32). The merge writes the same three files
    and sample-<j>.f32 for all samples in increasing j, which is what actor-update, actor-audit,
    phase_acceptance.py, phase_update_acceptance.py and training() read. Score bytes are copied
    unchanged (their sha256 is checked); the scores manifest names the suite it now belongs to.
    """
    out = Path(out)
    batches = [json.loads((d / "generated-batch.json").read_text()) for d in engine_dirs]
    first = batches[0]
    engines = len(engine_dirs)
    for e, b in enumerate(batches):
        same = all(b[k] == first[k] for k in ("weight_version", "generation_source", "request"))
        if b["engine_index"] != e or b["engines"] != engines or not same:
            raise ValueError(f"engine {e} generation does not belong to this merge")
        if [c["id"] for c in b["samples"]] != [f"fresh-{b['weight_version']}-{j}" for j in b["sample_indices"]]:
            raise ValueError(f"engine {e} sample ids do not match its global sample indices")
    request = first["request"]
    total = len(request["prompts"]) * request["samples_per_prompt"]
    owner = {}
    for e, b in enumerate(batches):
        for j in b["sample_indices"]:
            if j in owner:
                raise ValueError(f"sample {j} generated by engines {owner[j]} and {e}")
            owner[j] = e
    if sorted(owner) != list(range(total)):
        raise ValueError("engines did not generate every requested sample exactly once")
    samples, rows, sources = [None] * total, [None] * total, []
    for e, (directory, b) in enumerate(zip(engine_dirs, batches)):
        suite = json.loads((directory / "generated-suite.json").read_text())
        if suite["samples"] != b["samples"]:
            raise ValueError(f"engine {e} generated suite differs from its batch")
        scores = json.loads((directory / "scores.json").read_text())
        if [r["id"] for r in scores["rows"]] != [c["id"] for c in b["samples"]]:
            raise ValueError(f"engine {e} scores do not cover its samples in order")
        sources.append(scores)
        for j, sample, row in zip(b["sample_indices"], b["samples"], scores["rows"]):
            data = (directory / row["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"engine {e} score file {row['file']} hash differs")
            name = f"sample-{j:04d}.f32"
            (out / name).write_bytes(data)
            samples[j], rows[j] = sample, dict(row, file=name)
    for key in ("dtype", "encoding", "snapshot_sha256", "temperature", "top_k", "top_p"):
        if any(s[key] != sources[0][key] for s in sources):
            raise ValueError(f"engine score manifests differ in {key}")
    # Written as verl phase_runtime.py write() does, so the suite hash is that of these bytes.
    suite_text = json.dumps(dict(samples=samples, scope=json.loads(
        (engine_dirs[0] / "generated-suite.json").read_text())["scope"]), indent=2) + "\n"  # fmt: skip
    (out / "generated-suite.json").write_text(suite_text)
    manifest = {k: sources[0][k] for k in ("dtype", "encoding", "snapshot_sha256", "temperature", "top_k", "top_p")}
    manifest.update(
        input_suite_sha256=hashlib.sha256(suite_text.encode()).hexdigest(),
        producer=dict(
            engine=sources[0]["producer"]["engine"],
            weight_version=first["weight_version"],
            role="rollout",
            merged_from=[s["producer"] for s in sources],
        ),
        rows=rows,
    )
    write(out / "scores.json", manifest)
    write(
        out / "generated-batch.json",
        dict(
            weight_version=first["weight_version"],
            engines=engines,
            sample_indices=list(range(total)),
            merged_from=[str(d.name) for d in engine_dirs],
            generation_source=first["generation_source"],
            samples=samples,
            request=request,
            # Engines generate concurrently; the slowest engine bounds the phase.
            generation_seconds=max(b["generation_seconds"] for b in batches),
            engine_generation_seconds=[b["generation_seconds"] for b in batches],
            response_tokens=sum(b["response_tokens"] for b in batches),
        ),
    )


def verification_view(rollout, engine):
    """rollout/verify-engine-e: engine e's placement and readback (links) with the merged scores (copies).

    phase_acceptance.py reads all of these from one --rollout directory and requires score files to
    resolve inside it, so the scores are copied; the readback tensors are only linked.
    """
    view = Path(rollout) / f"verify-engine-{engine}"
    view.mkdir()
    for name in ENGINE_EVIDENCE:
        (view / name).symlink_to(Path("..") / f"engine-{engine}" / name)
    manifest = json.loads((Path(rollout) / "scores.json").read_text())
    for row in manifest["rows"]:
        (view / row["file"]).write_bytes((Path(rollout) / row["file"]).read_bytes())
    (view / "scores.json").write_bytes((Path(rollout) / "scores.json").read_bytes())
    return view


def sha256_file(path):
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def completed_steps(group):
    """Receipts of the leading run of fully complete, verified steps (1..3) of a prior trajectory.

    Complete = steps.json entry PASS + checkpoint-v{k}/manifest.json + update-{k}/policy-v{k}.pt.
    The first incomplete step ends the prefix; later steps are never counted.
    """
    group = Path(group)
    path = group / "steps.json"
    steps = json.loads(path.read_text()) if path.is_file() else []
    done = []
    for k in (1, 2, 3):
        entry = next((s for s in steps if s.get("update") == k), None)
        if not (
            entry
            and entry.get("post_update_fresh_and_fixed_verification") == "PASS"
            and (group / f"checkpoint-v{k}" / "manifest.json").is_file()
            and (group / f"update-{k}" / f"policy-v{k}.pt").is_file()
        ):
            break
        done.append(entry)
    return done


def step_dirs(k):
    """Directories the final verifier (and aggregator) read for completed step k."""
    return [
        f"v{k - 1}-generate",
        f"update-{k}",
        f"checkpoint-v{k}",
        f"v{k}-post-generate",
        f"v{k}-actor-audit",
        f"v{k}-fixed-actor",
        f"v{k}-fixed-rollout",
    ]


def link_prior_steps(work, group, prior_group, count):
    """Relative symlinks (resolvable inside the /experiment mount) to a prior run's step dirs; no copies."""
    work_real = Path(os.path.realpath(work))
    group_real = os.path.realpath(group)
    links = []
    for k in range(1, count + 1):
        for name in step_dirs(k):
            src = Path(prior_group) / name
            if not src.is_dir():
                raise RuntimeError(f"resume source step directory missing: {src}")
            real = Path(os.path.realpath(src))
            real.relative_to(work_real)  # must live under the mounted work dir
            (group / name).symlink_to(os.path.relpath(real, group_real))
            links.append(dict(name=name, target=str(real)))
    return links


def resume_plan(prior_group):
    """(count, policy, checkpoint, receipts) to continue a prior dapo trajectory; count 0 = from scratch."""
    prior_group = Path(prior_group)
    done = completed_steps(prior_group) if prior_group.is_dir() else []
    count = len(done)
    if not count:
        return 0, None, None, []
    real = Path(os.path.realpath(prior_group))
    receipts = []
    for r in done:
        receipts.append(dict(r, resumed_from=dict(group=str(real), upstream=r.get("resumed_from"))))
    policy = Path(os.path.realpath(real / f"update-{count}" / f"policy-v{count}.pt"))
    checkpoint = Path(os.path.realpath(real / f"checkpoint-v{count}"))
    return count, policy, checkpoint, receipts


def first_generation(work, run, rows, image, profile, initial_policy, dataset):
    """Weight-version-0 generation only: the first launch of training(), without the update."""
    group = run / profile["id"] / dataset
    group.mkdir(parents=True)
    generation = launch(
        work,
        run,
        rows,
        image,
        profile,
        "rollout-generate",
        group / "v0-generate",
        version=0,
        policy=initial_policy,
        batch=work / f"data/requests-N/{dataset}-step1.json",
        timeout_seconds=PHASE_TIMEOUT_SECONDS[dataset],
    )
    return dict(generation=generation)


def training(
    work, run, rows, image, profile, initial_policy, dataset,
    *, start_version=0, initial_checkpoint=None, prior_receipts=None,
):  # fmt: skip
    """Three-update trajectory; with start_version > 0 the first start_version steps come from a prior run.

    prior_receipts: completed steps' receipts, each carrying resumed_from.group (the prior group dir).
    initial_policy / initial_checkpoint: the prior run's policy-v{start} and checkpoint-v{start}, used read-only.
    """
    group = run / profile["id"] / dataset
    group.mkdir(parents=True)
    timeout = PHASE_TIMEOUT_SECONDS[dataset]
    policy, checkpoint = initial_policy, initial_checkpoint
    receipts = []
    links = []
    if start_version:
        if not 0 < start_version <= 3 or len(prior_receipts or []) != start_version or checkpoint is None:
            raise ValueError("resume needs start_version receipts and an initial checkpoint")
        links = link_prior_steps(work, group, prior_receipts[0]["resumed_from"]["group"], start_version)
        receipts = [dict(r) for r in prior_receipts]
        write(group / "steps.json", receipts)
    for version in range(start_version, 3):
        step_started = time.monotonic()
        request = work / f"data/requests-N/{dataset}-step{version + 1}.json"
        generated = group / f"v{version}-generate"
        generation = launch(
            work,
            run,
            rows,
            image,
            profile,
            "rollout-generate",
            generated,
            version=version,
            policy=policy,
            batch=request,
            timeout_seconds=timeout,
        )
        update = group / f"update-{version + 1}"
        next_checkpoint = group / f"checkpoint-v{version + 1}"
        train = launch(
            work,
            run,
            rows,
            image,
            profile,
            "actor-update",
            update,
            version=version,
            batch=generated / "generated-batch.json",
            resume=checkpoint,
            checkpoint=next_checkpoint,
            timeout_seconds=timeout,
        )
        policy, checkpoint = update / f"policy-v{version + 1}.pt", next_checkpoint
        raw = json.loads((generated / "generated-batch.json").read_text())
        receipt = dict(
            update=version + 1,
            generation=generation,
            actor=train,
            response_tokens=raw["response_tokens"],
            raw_rewards=[c["raw_reward"] for c in raw["samples"]],
            post_update_fresh_and_fixed_verification="PENDING",
        )
        receipts.append(receipt)
        write(group / "steps.json", receipts)
        # Every update, including the third, gets a fresh generation at its new weights.
        post = group / f"v{version + 1}-post-generate"
        post_request = work / f"data/requests-N/{dataset}-step4.json" if version == 2 else request
        post_generation = launch(
            work,
            run,
            rows,
            image,
            profile,
            "rollout-generate",
            post,
            version=version + 1,
            policy=policy,
            batch=post_request,
            timeout_seconds=timeout,
        )
        audit = group / f"v{version + 1}-actor-audit"
        launch(
            work,
            run,
            rows,
            image,
            profile,
            "actor-audit",
            audit,
            version=version + 1,
            resume=checkpoint,
            batch=post / "generated-batch.json",
            timeout_seconds=timeout,
        )
        fresh = verify_engines(
            work, run, image, profile, audit, post, policy, audit, suite=post / "generated-suite.json",
            merged=True,
        )  # fmt: skip
        fixed_actor = group / f"v{version + 1}-fixed-actor"
        launch(
            work,
            run,
            rows,
            image,
            profile,
            "actor-audit",
            fixed_actor,
            version=version + 1,
            resume=checkpoint,
            timeout_seconds=timeout,
        )
        fixed_rollout = group / f"v{version + 1}-fixed-rollout"
        launch(
            work,
            run,
            rows,
            image,
            profile,
            "rollout-score",
            fixed_rollout,
            version=version + 1,
            policy=policy,
            timeout_seconds=timeout,
        )
        fixed = verify_engines(work, run, image, profile, fixed_actor, fixed_rollout, policy, fixed_actor)
        receipt.update(
            post_update_fresh_and_fixed_verification="PASS",
            fresh_verification=fresh,
            fixed_verification=fixed,
            post_update_generation=post_generation,
            end_to_end_step_seconds=time.monotonic() - step_started,
        )
        # Rank receipts represent one logical batch; PP ranks never multiply token counts.
        for rank in range(actor_nproc(profile)):
            evidence = json.loads((update / f"actor-rank-{rank}-v{version + 1}.json").read_text())
            if (
                not evidence["gradients_finite"]
                or not evidence["gradients_nonzero"]
                or not evidence["changed_parameters"]
            ):
                raise RuntimeError("native effective-update evidence failed")
            if not evidence["optimizer_continuity"] or evidence["weight_version"] != version + 1:
                raise RuntimeError("native optimizer/version continuity failed")
        write(group / "steps.json", receipts)
    command = container_base(work, run, [], image, group, gpu=False)
    command += [
        "-m",
        "verl.experimental.rl_kernel.phase_update_acceptance",
        "--root",
        mapped(work, group),
        "--output",
        "/outputs/update-verification.json",
    ]
    if omits_frozen(profile):
        command += ["--model-lock", model_lock(work, profile)[1]]
    cid = subprocess.check_output(command, text=True).strip()
    with (group / "update-verifier.log").open("w") as log:
        verified = subprocess.run(["docker", "start", "-a", cid], stdout=log, stderr=subprocess.STDOUT)
    if verified.returncode:
        raise RuntimeError(
            "independent three-update replay failed; see " + str(group / "update-verification.json")
        )
    result = dict(
        status="PASS",
        scope="three effective updates, complete recovery and independent post-v1/v2/v3 audits",
        completed_updates=3,
        dataset=dataset,
        steps=receipts,
        resumed_updates=start_version,
        resume_links=links,
    )
    write(group / "result.json", result)
    return result


def acquire_gpu_locks(work, gpus, stack, node=None):
    """Hold one exclusive flock per physical GPU plus the legacy global lock in shared mode.

    Disjoint pools can run concurrently; overlapping pools and old-style exclusive
    holders of execute-N.lock conflict. On failure everything taken is released.
    With `node` (a hostname) the GPU lock names carry it, one set per node of a multi-node run.
    """
    with contextlib.ExitStack() as taken:
        legacy = taken.enter_context((work / "execute-N.lock").open("a"))
        try:
            fcntl.flock(legacy, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("legacy execute-N.lock is held exclusively by another driver") from exc
        names, busy = [], []
        for g in sorted(gpus):
            name = f"execute-N-gpu{g}.lock" if node is None else f"execute-N-{node}-gpu{g}.lock"
            handle = taken.enter_context((work / name).open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                busy.append(g)
            names.append(name)
        if busy:
            raise RuntimeError(f"physical GPU(s) {busy} already locked by another matrix run")
        stack.push(taken.pop_all())
    return names


def build_provenance(image, runtime):
    return dict(
        image_id=image,
        sources=runtime["sources"],
        trace_audit_pattern=os.environ.get("RLK_TRACE_AUDIT_PATTERN"),
        source_overrides=list(SOURCE_OVERRIDES),
    )


def check_correctness_run(correctness_run, groups, image, runtime_lock):
    """Per-group `correctness_from` records; refuse unless every group is CORRECTNESS_PASS on this image."""
    root = Path(correctness_run).resolve()
    runtime = json.loads(Path(runtime_lock).read_text())
    if runtime["image_id"] != image:
        raise ValueError("runtime image lock differs")
    summary_path = root / "summary.json"
    if not summary_path.is_file() or not (root / "provenance.json").is_file():
        raise ValueError(f"{root}: correctness run needs summary.json and provenance.json")
    if json.loads((root / "provenance.json").read_text()).get("image_id") != image:
        raise ValueError("correctness run image_id differs from this run's image")
    summary = json.loads(summary_path.read_text())
    records = {}
    for name in groups:
        if summary.get(name, {}).get("status") != "CORRECTNESS_PASS":
            raise ValueError(f"{name}: correctness run summary status is not CORRECTNESS_PASS")
        verification = root / name / "copy" / "update-verification.json"
        if not verification.is_file():
            raise ValueError(f"{name}: correctness run has no copy/update-verification.json")
        records[name] = dict(
            run_root=str(root),
            summary_sha256=sha256_file(summary_path),
            update_verification=str(verification),
            update_verification_sha256=sha256_file(verification),
        )
    return records


def check_resume_run(resume_target, provenance):
    """Phase checkpoints embed provenance and must match exactly; resume only within the same image/sources."""
    root = Path(resume_target).resolve()
    path = root / "provenance.json"
    if not path.is_file():
        raise ValueError(f"{root}: resume run has no provenance.json")
    if json.loads(path.read_text()) != provenance:
        raise ValueError("resume run provenance (image/sources/trace pattern) differs; resume refused")
    return root


def check_health_receipt(health, image, gpus, profiles_to_run):
    """Accept a health/RCCL receipt only for its exact image and a run pool inside the pool it qualified.

    A receipt without `qualified_physical_gpus` is the original eight-GPU receipt (world size 8 = GPUs 0..7). A pool-scoped
    receipt must have world size == its pool size, and cannot qualify a group whose phases need more GPUs than the pool.
    """
    qualified = health.get("qualified_physical_gpus")
    if qualified is None:
        qualified = list(range(8)) if health.get("communication_world_size") == 8 else []
    if (
        health["status"] != "PASS"
        or health["image_id"] != image
        or not qualified
        or health["communication_world_size"] != len(qualified)
    ):
        raise ValueError("health/communication receipt does not qualify this exact runtime image")
    if not set(gpus) <= set(qualified):
        raise ValueError(
            f"selected GPUs {sorted(gpus)} are not inside the receipt's qualified pool {sorted(qualified)}"
        )
    too_big = [p["id"] for p in profiles_to_run if p["peak_physical_gpus"] > len(qualified)]
    if too_big:
        raise ValueError(
            f"{', '.join(too_big)} need more GPUs than the {len(qualified)}-GPU qualified pool; use an 8-GPU receipt"
        )


def check_node_health_receipts(receipts, images, gpus, profile, hosts):
    """One receipt per node, each qualifying that node's GPUs and image for the profile's per-node share.

    Receipt k must name node k's host (qualify.py records `hostname`). These receipts qualify each
    node's own GPUs and intra-node RCCL only; nothing here qualifies communication across nodes.
    """
    if not len(receipts) == len(images) == len(hosts) == node_count(profile):
        raise ValueError(f"{profile['id']} needs one health receipt and one image per node, in node order")
    share = dict(profile, peak_physical_gpus=-(-profile["peak_physical_gpus"] // node_count(profile)))
    for health, image, host in zip(receipts, images, hosts):
        if health.get("hostname") != host["hostname"]:
            raise ValueError(f"health receipt for {host['name']} comes from {health.get('hostname')}")
        check_health_receipt(health, image, gpus, [share])


# Image label holding the recipes commit (seven-layer Dockerfile: org.opencontainers.image.revision=RECIPE_COMMIT).
REVISION_LABEL = "org.opencontainers.image.revision"


def source_identity(runtime):
    """What an image was built from, as its runtime lock records it.

    build.py writes recipe_commit (the recipes HEAD it built) and sources (sources.lock.json), and passes
    BASE_IMAGE=sources.base_image.reference, RLK_SHA/RLK_TREE=sources.kernel.commit/tree and
    VERL_SHA/VERL_TREE=sources.verl.commit/tree to the Dockerfile, which checks out exactly those
    commits and trees. The N1-N5 prepare script adds gpu_arch to the final lock.
    """
    sources = runtime["sources"]
    return dict(
        recipe_commit=runtime["recipe_commit"],
        base_image=sources["base_image"]["reference"],
        rl_kernel=dict(commit=sources["kernel"]["commit"], tree=sources["kernel"]["tree"]),
        verl=dict(commit=sources["verl"]["commit"], tree=sources["verl"]["tree"]),
        gpu_arch=runtime.get("gpu_arch"),
    )


def check_node_images(hosts, images, runtimes, inspect):
    """Each node's image ID is present there, matches its runtime lock and label; all share one source identity.

    `inspect(host, image, format)` runs `docker image inspect --format=<format> <image>` on that host.
    """
    if not len(hosts) == len(images) == len(runtimes):
        raise ValueError("give one --image and one --runtime-lock per node, in --nodes order")
    identities = []
    for host, image, runtime in zip(hosts, images, runtimes):
        if runtime["image_id"] != image:
            raise ValueError(f"runtime lock of {host['name']} names image {runtime['image_id']}, not {image}")
        if runtime.get("hostname") != host["hostname"]:  # build.py records the build host
            raise ValueError(f"runtime lock for {host['name']} was built on {runtime.get('hostname')}")
        if inspect(host, image, "{{.Id}}") != image:
            raise ValueError(f"image {image} is not present on {host['name']}")
        label = inspect(host, image, '{{index .Config.Labels "' + REVISION_LABEL + '"}}')
        if label != runtime["recipe_commit"]:
            raise ValueError(f"image on {host['name']} was built from recipes {label}, its lock says otherwise")
        identities.append(source_identity(runtime))
    if any(identity != identities[0] for identity in identities):
        raise ValueError(f"node images differ in source identity: {identities}")
    return identities[0]


def run(
    work, image, gpus, groups, runtime_lock, shared_policy, health_receipt, fixed_actor=None,
    *, target_only=False, correctness_run=None, resume_target=None, target_dataset="dapo", nodes=None,
    first_generation_only=False,
):  # fmt: skip
    """image, runtime_lock, health_receipt: one each; for a multi-node group, lists in `nodes` order."""
    targets = {p["id"]: p for p in all_profiles()}
    if not groups or len(set(groups)) != len(groups) or set(groups) - set(targets):
        raise ValueError("select unique groups from N1..N5")
    multi = [targets[g] for g in groups if node_count(targets[g]) > 1]
    if multi:
        if len(groups) != 1:
            raise ValueError("a multi-node group runs alone")
        if not nodes or len(set(nodes)) != len(nodes) or len(nodes) != node_count(multi[0]):
            raise ValueError(f"{groups[0]} needs {node_count(multi[0])} distinct --nodes, the first one this host")
    elif nodes:
        raise ValueError("--nodes is only valid with a multi-node group")
    if not gpus or len(set(gpus)) != len(gpus) or any(g not in range(8) for g in gpus):
        raise ValueError("select unique physical GPU ordinals in 0..7")
    if target_dataset not in TARGET_DATASETS:
        raise ValueError(f"target dataset must be one of {TARGET_DATASETS}")
    if target_only and not correctness_run:
        raise ValueError("--target-only requires --correctness-run")
    if correctness_run and not target_only:
        raise ValueError("--correctness-run is only valid with --target-only")
    if resume_target and not target_only:
        raise ValueError("--resume-target is only valid with --target-only")
    if multi and target_only:
        raise ValueError("--target-only is not supported for a multi-node group")
    correctness_from, resume_root = {}, None
    if target_only:
        if not runtime_lock:
            raise ValueError("runtime lock required")
        correctness_from = check_correctness_run(correctness_run, groups, image, runtime_lock)
        if resume_target:
            resume_root = check_resume_run(
                resume_target, build_provenance(image, json.loads(Path(runtime_lock).read_text()))
            )
    # N5 always runs last so it can never delay or block N1..N4.
    primary = [targets[name] for name in sorted(groups, key=lambda n: n == "N5")]
    common_profile = next((p for p in primary if p["id"] != "N5"), targets["N1"])
    if any(p["peak_physical_gpus"] > len(gpus) * node_count(p) for p in primary):
        raise ValueError("physical pool too small; do not reduce target TP")
    runs = work / "runs-N"
    runs.mkdir(exist_ok=True)
    hosts = identify_nodes(nodes) if multi else None
    if multi:
        images, runtimes = list(image), [json.loads(Path(path).read_text()) for path in runtime_lock]

        def inspect(host, image_id, fmt):
            argv = docker(host, "image", "inspect", "--format=" + fmt, image_id)
            return subprocess.check_output(argv, text=True).strip()

        identity = check_node_images(hosts, images, runtimes, inspect)
        image = {host["hostname"]: image_id for host, image_id in zip(hosts, images)}
    with contextlib.ExitStack() as locks:
        if multi:
            gpu_locks = [n for host in hosts for n in acquire_gpu_locks(work, gpus, locks, node=host["hostname"])]
        else:
            gpu_locks = acquire_gpu_locks(work, gpus, locks)
        run_root = runs / (
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
        )
        run_root.mkdir()
        if not health_receipt:
            raise ValueError("single-GPU health and eight-GPU communication receipt required")
        if multi:
            receipts = [json.loads(Path(path).read_text()) for path in health_receipt]
            check_node_health_receipts(receipts, images, gpus, multi[0], hosts)
        else:
            receipts = [json.loads(health_receipt.read_text())]
            check_health_receipt(receipts[0], image, gpus, primary)
        health = receipts[0]
        if shared_policy:
            policy = json.loads(shared_policy.read_text())
            import hashlib

            digest = hashlib.sha256(shared_policy.read_bytes()).hexdigest()
            if any(r["resource_policy_sha256"] != digest for r in receipts):
                raise ValueError("shared exception changed since health qualification")
            write(run_root / "resource-policy-lock.json", policy)
        if multi:
            write(run_root / "health-receipt.json", dict(nodes={h["hostname"]: r for h, r in zip(hosts, receipts)}))
        else:
            write(run_root / "health-receipt.json", health)
        rows = allocate_nodes(hosts, gpus) if multi else allocation(gpus)
        write(run_root / "allocation.json", rows)
        if multi:
            provenance = dict(
                build_provenance(image, runtimes[0]),
                source_identity=identity,
                node_runtime_locks={h["hostname"]: str(Path(p).resolve()) for h, p in zip(hosts, runtime_lock)},
            )
            write(run_root / "provenance.json", provenance)
        else:
            runtime = json.loads(runtime_lock.read_text())
            if runtime["image_id"] != image:
                raise ValueError("runtime image lock differs")
            write(run_root / "provenance.json", build_provenance(image, runtime))
        summary = {
            p["id"]: dict(status="NOT_RUN", fixed_weight="NOT_RUN", updates=0, target_load="NOT_RUN")
            for p in (multi or profiles())
        }
        for name, record in correctness_from.items():
            summary[name]["correctness_from"] = record
        if target_only:
            write(
                run_root / "target-only.json",
                dict(
                    correctness_run=str(Path(correctness_run).resolve()),
                    resume_target=str(resume_root) if resume_root else None,
                    target_dataset=target_dataset,
                ),
            )
        for name in set(summary) - set(groups):
            summary[name].update(status="DEFERRED", reason="not selected for this run")
        policy_record = dict(
            selected_physical_gpus=gpus,
            gpu_locks=gpu_locks,
            selected_groups=groups,
            machine_gpus=8,
            local_lock_is_reservation=False,
            phase_checks="actual active devices only",
        )
        if multi:
            policy_record.update(
                nodes=hosts,
                cross_node_communication="not qualified by the per-node health receipts",
            )
        write(run_root / "resource-policy.json", policy_record)
        write(run_root / "summary.json", summary)
        summarize(run_root)
        common = fixed_actor or run_root / "common-fixed-actor"
        if fixed_actor:
            score = json.loads((common / "scores.json").read_text())
            import hashlib

            if (
                score["input_suite_sha256"]
                != hashlib.sha256((work / "evidence/fixed-input-suite.json").read_bytes()).hexdigest()
                or score["producer"]["weight_version"] != 0
            ):
                raise ValueError("retained actor snapshot/suite/version does not qualify")
            write(
                run_root / "retained-fixed-actor.json",
                dict(
                    path=str(common), scope="actual prior independent actor forward; original snapshot only"
                ),
            )
        else:
            launch(work, run_root, rows, image, common_profile, "actor-score", common)
        initial_policy = common / "policy-v0.pt"
        policies = {}
        for profile in primary:
            name = profile["id"]
            base = run_root / name
            base.mkdir()
            summary[name].update(status="RUNNING", fixed_weight="RUNNING")
            write(run_root / "summary.json", summary)
            try:
                policy0, reference = initial_policy, common
                if name == "N5":
                    # EP4/DP4 actor topology differs from the common EP1 actor: score it on its own,
                    # require bitwise equality with the EP1 actor, then pin rollout to the EP4 actor.
                    reference = base / "fixed-actor"
                    launch(work, run_root, rows, image, profile, "actor-score", reference)
                    cross = compare_actor_scores(reference, common)
                    write(base / "ep4-vs-ep1-actor.json", cross)
                    if not cross["compared"] or cross["mismatch"]:
                        raise RuntimeError(
                            f"N5 EP4 actor scores differ from EP1 actor: {cross['mismatch']} of {cross['expected']}"
                        )
                    manifests = [
                        json.loads((d / "policy-v0-manifest.json").read_text()) for d in (reference, common)
                    ]
                    if not manifests[0] or manifests[0] != manifests[1]:
                        raise RuntimeError("N5 EP4 actor initial policy export differs from the EP1 export")
                    policy0 = reference / "policy-v0.pt"
                policies[name] = policy0
                rollout = base / "fixed-rollout"
                launch(work, run_root, rows, image, profile, "rollout-score", rollout, policy=policy0)
                verification = verify_engines(
                    work, run_root, image, profile, reference, rollout, policy0, rollout
                )
                summary[name].update(fixed_weight="PASS", fixed_verification=verification)
                write(run_root / "summary.json", summary)
                summarize(run_root)
                if target_only:
                    # Copy-task correctness is taken from the referenced run (see correctness_from).
                    summary[name].update(status="TARGET_PENDING")
                elif not profile.get("copy_training", True):
                    # The profile states why copy training cannot run (matrix.py); the target load is the
                    # three-update acceptance, from the same original policy.
                    summary[name].update(status="TARGET_PENDING", copy_training="NOT_APPLICABLE")
                else:
                    correct = training(work, run_root, rows, image, profile, policy0, "copy")
                    summary[name].update(status="CORRECTNESS_PASS", updates=correct["completed_updates"])
            except ResourceConflict:
                raise
            except Exception as e:
                summary[name].update(status="FAIL", error=str(e))
                if summary[name]["fixed_weight"] == "RUNNING":
                    summary[name]["fixed_weight"] = "FAIL"
                partial = run_root / name / "copy/steps.json"
                if partial.exists():
                    saved = json.loads(partial.read_text())
                    summary[name].update(
                        recorded_optimizer_steps=len(saved),
                        independently_audited_steps=sum(
                            s["post_update_fresh_and_fixed_verification"] == "PASS" for s in saved
                        ),
                    )
            write(run_root / "summary.json", summary)
            summarize(run_root)
        # Real-data load is its own fresh three-update trajectory and cannot replace correctness.
        for profile in primary:
            name = profile["id"]
            copy_skipped = summary[name].get("copy_training") == "NOT_APPLICABLE"
            expected = "TARGET_PENDING" if target_only or copy_skipped else "CORRECTNESS_PASS"
            if summary[name]["status"] != expected:
                continue
            try:
                resume = {}
                if resume_root:
                    count, r_policy, r_checkpoint, r_receipts = resume_plan(
                        resume_root / name / target_dataset
                    )
                    summary[name]["resume"] = dict(from_run=str(resume_root), completed_updates=count)
                    if count:
                        resume = dict(
                            start_version=count, initial_checkpoint=r_checkpoint, prior_receipts=r_receipts
                        )
                        write(run_root / "summary.json", summary)
                if first_generation_only:
                    first_generation(work, run_root, rows, image, profile, policies[name], target_dataset)
                    summary[name].update(status="FIRST_GENERATION_ONLY", target_dataset=target_dataset)
                    write(run_root / "summary.json", summary)
                    continue
                target = training(
                    work, run_root, rows, image, profile,
                    r_policy if resume else policies[name], target_dataset, **resume,
                )  # fmt: skip
                summary[name].update(
                    target_load="PASS",
                    target_updates=target["completed_updates"],
                    target_dataset=target_dataset,
                )
                if resume:
                    summary[name]["resume"]["links"] = target["resume_links"]
                if target_only or copy_skipped:
                    summary[name]["status"] = "TARGET_ONLY_PASS"
            except ResourceConflict:
                raise
            except Exception as e:
                summary[name].update(target_load="FAIL", target_error=str(e), target_dataset=target_dataset)
                partial = run_root / name / target_dataset / "steps.json"
                if partial.exists():
                    # Updates that completed before the failure stay visible.
                    saved = json.loads(partial.read_text())
                    summary[name].update(
                        target_recorded_optimizer_steps=len(saved),
                        target_independently_audited_steps=sum(
                            s["post_update_fresh_and_fixed_verification"] == "PASS" for s in saved
                        ),
                    )
                if target_only or copy_skipped:
                    summary[name]["status"] = "FAIL"
            write(run_root / "summary.json", summary)
            summarize(run_root)
        if "N5" in summary and "N5" not in groups:
            summary["N5"].update(
                status="DEFERRED",
                reason="not selected for this run; N5 EP4 experimental, GPU acceptance pending; no EP1 substitution",
                primary_correctness_gate=all(
                    summary[p["id"]]["status"] in ("CORRECTNESS_PASS", "TARGET_ONLY_PASS")
                    for p in profiles()[:4]
                ),
            )
        write(run_root / "summary.json", summary)
        summarize(run_root)
        print(run_root, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--image", nargs="+", required=True, help="one image ID per node of a multi-node group")
    ap.add_argument("--gpus", nargs="+", type=int, required=True)
    ap.add_argument("--groups", nargs="+", choices=[p["id"] for p in all_profiles()], required=True)
    ap.add_argument("--runtime-lock", type=Path, nargs="+", required=True, help="one per node of a multi-node group")
    ap.add_argument("--resource-policy", type=Path)
    ap.add_argument(
        "--health-receipt", type=Path, nargs="+", required=True, help="one per node of a multi-node group"
    )
    ap.add_argument("--nodes", nargs="+", help="ssh aliases of a multi-node group's nodes; the first is this host")
    ap.add_argument("--fixed-actor", type=Path)
    ap.add_argument(
        "--source-override",
        action="append",
        default=[],
        help="development: RL-Kernel=<clean git checkout> or verl=<...>, mounted over the image copy",
    )
    ap.add_argument(
        "--target-only",
        action="store_true",
        help="skip copy-task training; run fixed-weight + the target dataset only",
    )
    ap.add_argument(
        "--target-dataset",
        choices=TARGET_DATASETS,
        default="dapo",
        help="target workload; output goes to <group>/<dataset>/ (lccsmoke is diagnostic only)",
    )
    ap.add_argument(
        "--correctness-run",
        type=Path,
        help="run root whose summary shows CORRECTNESS_PASS (needs --target-only)",
    )
    ap.add_argument(
        "--resume-target",
        type=Path,
        help="earlier target-only run root to continue DAPO from (needs --target-only)",
    )
    ap.add_argument(
        "--first-generation-only",
        action="store_true",
        help="stop after the weight-version-0 generation of the target dataset (no update, no verification)",
    )
    args = ap.parse_args()
    if args.target_only and not args.correctness_run:
        ap.error("--target-only requires --correctness-run")
    if (args.correctness_run or args.resume_target) and not args.target_only:
        ap.error("--correctness-run/--resume-target require --target-only")
    counts = {len(args.image), len(args.runtime_lock), len(args.health_receipt)}
    if counts != {len(args.nodes) if args.nodes else 1}:
        ap.error("give one --image, --runtime-lock and --health-receipt, or one of each per --nodes entry")
    SOURCE_OVERRIDES[:] = [source_override(spec) for spec in args.source_override]
    single = not args.nodes
    run(
        args.work.resolve(),
        args.image[0] if single else args.image,
        args.gpus,
        args.groups,
        args.runtime_lock[0].resolve() if single else [p.resolve() for p in args.runtime_lock],
        args.resource_policy,
        args.health_receipt[0] if single else args.health_receipt,
        args.fixed_actor,
        target_only=args.target_only,
        correctness_run=args.correctness_run,
        resume_target=args.resume_target,
        target_dataset=args.target_dataset,
        nodes=args.nodes,
        first_generation_only=args.first_generation_only,
    )


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
"""Prepare the revised actor-TP1 matrix. Actual execution lives in execute.py."""

import argparse
import json
import os
from pathlib import Path


def profile(name, pp, tp, ep, etp, rollout_tp, dense_dp=1):
    if tp != 1 or etp != 1:
        raise ValueError("DSV4 actor TP and ETP must remain one")
    world = pp * tp * dense_dp
    if world % (pp * etp * ep):
        raise ValueError("expert topology does not form complete groups")
    edp = world // (pp * etp * ep)
    if edp != 1:
        raise ValueError("expert data parallelism must be exactly one")
    return dict(
        id=name,
        status="experimental",
        original_layers=list(range(7)),
        physical_gpu_selection="explicit executor pool; each phase uses only its actual rank count",
        actor=dict(
            pp=pp,
            tp=tp,
            ep=ep,
            etp=etp,
            dp=dense_dp,
            expert_dp=edp,
            cp=1,
            gpus=world,
            sequence_parallel=False,
        ),
        rollout=dict(pp=1, tp=rollout_tp, ep=1, dp=1, cp=1, gpus=rollout_tp, instances=1),
        phase_reuse=True,
        peak_physical_gpus=max(world, rollout_tp),
        actor_pp_layers=[list(range(7))] if pp == 1 else [[0, 1, 2, 3], [4, 5, 6]],
        update_limit=3,
        target_load=dict(prompts=8, responses_per_prompt=16, prompt_cap=1024, response_cap=7168),
        acceptance="Full fixed-weight bit parity, then 3 effective GRPO updates with post-v3 validation; startup is insufficient",
    )


def profiles():
    return [
        profile("N1", 2, 1, 1, 1, 1),
        profile("N2", 2, 1, 1, 1, 2),
        profile("N3", 2, 1, 1, 1, 4),
        profile("N4", 2, 1, 1, 1, 8),
        dict(
            profile("N5", 2, 1, 4, 1, 8, dense_dp=4),
            execution_gate="N1-N4 complete fixed-weight and three-update independent verification first",
            purpose="Expert partition/synchronization extension; not a DP performance test",
        ),
    ]


# The original 43-layer release, read in place (46 shards + model.safetensors.index.json).
# Its location is site-specific, so it comes from DSV4_ORIGINAL_MODEL_DIR and has no default.
def original_model_dir():
    path = os.environ.get("DSV4_ORIGINAL_MODEL_DIR")
    if not path:
        raise RuntimeError("set DSV4_ORIGINAL_MODEL_DIR to the directory of the original DeepSeek-V4-Flash checkpoint")
    return path



# Written by lock_checkpoint.py under the work dir; the model directory itself is read-only.
ORIGINAL_MODEL_LOCK = "models/DeepSeek-V4-Flash-original/checkpoint.lock.json"


def m4_half_profile():
    """Two-node half of M4-1 (models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-1.json).

    Kept from M4-1: actor TP1/EP8/ETP1/CP1, dense DP8, expert DP1 (actor lines 34-41), rollout TP8/PP1/EP1
    (rollout lines 241-246), one TP8 engine per node, phase reuse (strategy line 27), 3 updates, 8 prompts x
    16 responses, caps 1024/7168 (grpo lines 444-451), no MTP (model line 17). Halved: 2 nodes instead of 4,
    actor PP2 instead of PP4, 2 rollout instances instead of 4. PP is outermost, so node k holds stage k.
    """
    pp, ep, dense_dp, rollout_tp, instances = 2, 8, 8, 8, 2
    layers = list(range(43))
    world = pp * dense_dp
    return dict(
        id="M4H",
        status="experimental",
        nodes=2,
        gpus_per_node=8,
        model=dict(directory=original_model_dir(), lock=ORIGINAL_MODEL_LOCK, mtp=False),
        original_layers=layers,
        physical_gpu_selection="all 8 GPUs of each node; node k holds actor stage k and rollout engine k",
        actor=dict(
            pp=pp,
            tp=1,
            ep=ep,
            etp=1,
            dp=dense_dp,
            expert_dp=world // (pp * ep),
            cp=1,
            gpus=world,
            sequence_parallel=False,
        ),
        rollout=dict(pp=1, tp=rollout_tp, ep=1, dp=1, cp=1, gpus=rollout_tp, instances=instances),
        phase_reuse=True,
        peak_physical_gpus=max(world, rollout_tp * instances),
        actor_pp_layers=[layers[:22], layers[22:]],
        update_limit=3,
        target_load=dict(prompts=8, responses_per_prompt=16, prompt_cap=1024, response_cap=7168),
        acceptance="Full fixed-weight bit parity on every engine, then 3 effective GRPO updates with post-v3 validation",
        # The copy task cannot train the full model:
        # every copy sample scores 1.0, so every GRPO advantage is 0 and the update guard refuses.
        # The 43-layer acceptance load is DAPO (full-43l-no-dp README "3 effective updates" on DAPO);
        # it starts from the original policy, as after copy training.
        copy_training=False,
        # On long sequences PP stage 0 runs out of memory:
        # Megatron 1F1B keeps two microbatches of activations on stage 0 of PP2. The verl actor
        # instead runs forward(i) then backward(i) on every stage, with the same per-microbatch math and
        # gradient accumulation order (verl verl/experimental/rl_kernel/pipeline_schedule.py). Top-level,
        # not under "actor": the actor dict is part of the phase checkpoint provenance.
        actor_one_microbatch_in_flight=True,
        # Most of each rank file is the frozen FP4 routed experts and FP8 projections, which equal the original
        # checkpoint.
        # Phase checkpoints leave them out; restores load them from the original checkpoint and check every
        # original tensor against the lock (execute.py omits_frozen, verl phase_checkpoint.py OMIT_FROZEN).
        actor_checkpoint_omit_frozen=True,
    )


def m4_2_half_profile():
    """M4H with the M4-2 rollout (models/deepseek-v4/rocm/full-43l-no-dp/topology-matrix/configs/m4-2.json).

    Only the rollout differs from M4H: TP4/PP1/EP1 (m4-2.json lines 242-246) and two independent full-model
    engines per node on local GPUs 0-3 and 4-7 (full-43l-no-dp README line 21; engine_rank_map from line 305,
    whose first four engines sit on nodes 0 and 1). Halved like M4H: 4 engines on 2 nodes instead of 8 on 4.
    """
    base = m4_half_profile()
    tp, per_node, nodes = 4, 2, base["nodes"]
    # vLLM's share of each GPU (verl phase_runtime.py uses 0.30 when a profile does not set it). vLLM
    # gives the KV cache utilization x GPU memory minus the memory consumed by weights and runtime minus
    # the peak activation. At TP4 each GPU holds twice the weights it holds at TP8, so 0.30 can leave
    # little or no room for the KV cache on 43 layers; 0.50 leaves room for it.
    rollout = dict(
        pp=1, tp=tp, ep=1, dp=1, cp=1, gpus=tp, instances=per_node * nodes, gpu_memory_utilization=0.50
    )
    return dict(
        base,
        id="M4-2H",
        physical_gpu_selection=(
            "all 8 GPUs of each node; node k holds actor stage k, "
            "rollout engine 2k on GPUs 0-3 and 2k+1 on GPUs 4-7"
        ),
        rollout=rollout,
        peak_physical_gpus=max(base["actor"]["gpus"], tp * rollout["instances"]),
        # [node, local GPU] of each TP rank of each engine, as m4-2.json rollout.engine_rank_map.
        rollout_engine_rank_map=[
            [[e // per_node, (e % per_node) * tp + r] for r in range(tp)] for e in range(rollout["instances"])
        ],
    )


# Resource policy with no shared GPU contexts; health receipts hash this file (qualify.py).
EXCLUSIVE_POLICY = {"shared_contexts": []}


def multi_node_profiles():
    """Profiles that span nodes; kept out of profiles() so N1-N5 outputs and reports stay unchanged."""
    return [m4_half_profile(), m4_2_half_profile()]


def all_profiles():
    return profiles() + multi_node_profiles()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def geometry(p, cfg, tensor_parallel=None):
    """TP-sharded model dimensions; raises when the actor TP (or every given TP), EP or ETP does not divide them."""
    tp, etp, ep = (p["actor"][k] for k in ("tp", "etp", "ep"))
    dimensions = dict(
        hidden=cfg["hidden_size"],
        attention_heads=cfg["num_attention_heads"],
        index_heads=cfg["index_n_heads"],
        output_groups=cfg["o_groups"],
        vocab=cfg["vocab_size"],
    )
    if (
        any(v % size for v in dimensions.values() for size in (tensor_parallel or [tp]))
        or cfg["n_routed_experts"] % ep
        or cfg["moe_intermediate_size"] % etp
    ):
        raise ValueError("nondivisible model geometry for " + p["id"])
    return dimensions


def check_layers(p, cfg):
    """The model config, the profile's original layers and its contiguous PP stages must agree."""
    layers = p["original_layers"]
    if cfg["num_hidden_layers"] != len(layers) or layers != list(range(len(layers))):
        raise ValueError(f"{p['id']}: config has {cfg['num_hidden_layers']} layers, profile {len(layers)}")
    stages = p["actor_pp_layers"]
    if len(stages) != p["actor"]["pp"] or [x for s in stages for x in s] != layers:
        raise ValueError(f"{p['id']}: actor_pp_layers is not a contiguous split of the original layers")


def planned_ranks(p):
    """Planned (not observed) rank rows of a multi-node profile; node-major, PP outermost."""
    per_node, planned = p["gpus_per_node"], []
    actor = p["actor"]
    for rank in range(actor["gpus"]):
        pp, dp = divmod(rank, actor["dp"])
        experts = 256 // actor["ep"]
        ep = dp if actor["ep"] > 1 else 0
        planned.append(
            dict(
                group=p["id"],
                role="actor",
                kind="PLANNED_NOT_OBSERVED",
                node=rank // per_node,
                physical_gpu=rank % per_node,
                world_rank=rank,
                pp_rank=pp,
                tp_rank=0,
                ep_rank=ep,
                layers=p["actor_pp_layers"][pp],
                experts=list(range(ep * experts, (ep + 1) * experts)),
            )
        )
    tp = p["rollout"]["tp"]
    for engine in range(p["rollout"]["instances"]):
        for rank in range(tp):
            slot = engine * tp + rank
            planned.append(
                dict(
                    group=p["id"],
                    role="rollout",
                    kind="PLANNED_NOT_OBSERVED",
                    engine_index=engine,
                    node=slot // per_node,
                    physical_gpu=slot % per_node,
                    world_rank=rank,
                    pp_rank=0,
                    tp_rank=rank,
                    ep_rank=0,
                    layers=p["original_layers"],
                )
            )
    return planned


def prepare_multi_node(work):
    """Profiles, planned rank maps and CPU geometry checks of the multi-node profiles.

    The geometry is read from config.json in each profile's own model directory. Also writes the
    fixed-input suite, the same token-id suite prepare() writes for N1-N5, and the resource policy with
    no shared GPU contexts that the N1-N5 prepare script writes (evidence/amd-exclusive-policy.json).
    """
    write(work / "evidence" / "fixed-input-suite.json", fixed_suite())
    policy = work / "evidence" / "amd-exclusive-policy.json"
    if not policy.exists():
        write(policy, EXCLUSIVE_POLICY)
    elif json.loads(policy.read_text()) != EXCLUSIVE_POLICY:
        raise ValueError(f"{policy} differs from {EXCLUSIVE_POLICY}; it is never rewritten")
    for p in multi_node_profiles():
        config = Path(p["model"]["directory"]) / "config.json"
        cfg = json.loads(config.read_text())
        check_layers(p, cfg)
        dimensions = geometry(p, cfg, tensor_parallel=[p["actor"]["tp"], p["rollout"]["tp"]])
        write(work / "profiles" / (p["id"] + ".json"), p)
        write(work / "evidence" / f"planned-rank-map-{p['id']}.json", planned_ranks(p))
        write(
            work / "evidence" / f"topology-preflight-{p['id']}.json",
            dict(
                group=p["id"],
                model_config=str(config),
                ordinary_dp=p["actor"]["dp"],
                expert_dp=p["actor"]["expert_dp"],
                dimensions=dimensions,
                divisibility="CPU_CHECKED for actor TP, rollout TP, EP and ETP",
                layers="CPU_CHECKED: config num_hidden_layers equals original_layers; PP stages are contiguous",
                status="PENDING_GPU_QUALIFICATION",
            ),
        )


def fixed_suite():
    """Deterministic fixed-token replay inputs; token ids only, the same for every model of the family."""
    samples = []
    lengths = [3, 4, 5, 127, 128, 129, 511, 512, 513, 2047, 2048, 2049, 2177]
    for length in lengths:
        prompt = [10 + i % 1000 for i in range(length)]
        samples.append(
            dict(
                id=f"boundary-{length}",
                batch_id=f"single-{length}",
                prompt_ids=prompt,
                response_ids=[42, 43, 44],
                position_ids=list(range(length + 3)),
                mask="full-causal-unpadded-all-response-tokens",
            )
        )
    # Separate observations make AB, BA, and repetitions auditable without duplicate-rank counting.
    for batch, order in [("AB", [127, 2177]), ("BA", [2177, 127]), ("AB-repeat", [127, 2177])]:
        for index, length in enumerate(order):
            samples.append(
                dict(
                    id=f"{batch}-{index}",
                    batch_id=batch,
                    prompt_ids=[10 + i % 1000 for i in range(length)],
                    response_ids=[42, 43, 44],
                    position_ids=list(range(length + 3)),
                    mask="full-causal-unpadded-all-response-tokens",
                )
            )
    return dict(scope="deterministic fixed-token replay inputs; not generated GRPO data", samples=samples)


def prepare(work):
    (work / "profiles").mkdir(parents=True, exist_ok=True)
    for p in profiles():
        write(work / "profiles" / (p["id"] + ".json"), p)
    # Planned mappings are explicitly not evidence of live ranks.
    planned = []
    for p in profiles():
        for rank in range(p["actor"]["gpus"]):
            pp, within_stage = divmod(rank, p["actor"]["tp"] * p["actor"]["dp"])
            dp, tp = divmod(within_stage, p["actor"]["tp"])
            ep = dp if p["actor"]["ep"] > 1 else 0
            experts = p["actor"]["ep"]
            planned.append(
                dict(
                    group=p["id"],
                    role="actor",
                    kind="PLANNED_NOT_OBSERVED",
                    physical_gpu=rank,
                    world_rank=rank,
                    pp_rank=pp,
                    tp_rank=tp,
                    ep_rank=ep,
                    etp_rank=tp if experts == 1 else 0,
                    layers=p["actor_pp_layers"][pp],
                    experts=list(range(ep * (256 // experts), (ep + 1) * (256 // experts))),
                )
            )
        for rank in range(p["rollout"]["gpus"]):
            planned.append(
                dict(
                    group=p["id"],
                    role="rollout",
                    kind="PLANNED_NOT_OBSERVED",
                    physical_gpu=rank,
                    world_rank=rank,
                    pp_rank=0,
                    tp_rank=rank,
                    ep_rank=0,
                    layers=list(range(7)),
                )
            )
    write(work / "evidence" / "planned-rank-map-N.json", planned)
    write(work / "evidence" / "fixed-input-suite.json", fixed_suite())
    cfg = json.loads((work / "models/DeepSeek-V4-Flash-7L/config.json").read_text())
    checks = []
    for p in profiles():
        dimensions = geometry(p, cfg)
        checks.append(
            dict(
                group=p["id"],
                ordinary_dp=p["actor"]["dp"],
                expert_dp=1,
                dimensions=dimensions,
                divisibility="CPU_CHECKED",
                quantized_cut_alignment="NOT_GPU_VALIDATED",
                sequence_parallel=p["actor"]["sequence_parallel"],
                status="PENDING_GPU_QUALIFICATION" if p["id"] == "N5" else "BLOCKED",
                blockers=[
                    "GPU0 root-owned process cannot be signalled by this account",
                    "N5 EP4 implementation pending GPU qualification (needs all 8 GPUs after N1-N4)"
                    if p["id"] == "N5"
                    else "Rollout TP computation/resharding still needs qualification",
                    "Native phased GRPO implementation and recovery require actual GPU qualification",
                ],
            )
        )
    write(work / "evidence" / "topology-preflight-N.json", checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["prepare", "prepare-multi-node"])
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    (prepare if args.action == "prepare" else prepare_multi_node)(args.work.resolve())


if __name__ == "__main__":
    main()

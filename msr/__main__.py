"""Run Modality-Specific Reconstruction for node classification or link prediction."""

import argparse
import json
import os
from copy import deepcopy
from pathlib import Path

os.environ.setdefault("DGLBACKEND", "pytorch")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import dgl
import numpy as np
import torch

from .data import demo_data, fingerprints, input_files, load_graph, load_split, make_queries
from .model import downstream_features, fit_encoder, fit_modality_scale, fit_residuals
from .protocol import (
    adjacency_lists,
    canonical_relations,
    crossfit_partition,
    node_analysis_sets,
    node_partition,
    propagation_edges,
    relation_partition,
    stream_seed,
)
from .readout import fit_link_readout, fit_node_readout


def load_protocol():
    return json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))


def graph_inputs(args, pairs, n, root, name):
    if args.task == "lp":
        split = (
            load_split(args.split, len(pairs))
            if args.split
            else relation_partition(pairs, stream_seed(root, name, "LP_split"))
        )
        message_pairs = pairs[split["train"]]
    else:
        split = (
            load_split(args.split, n)
            if args.split
            else node_partition(n, stream_seed(root, name, "NC_split"))
        )
        message_pairs = pairs
    source, destination = propagation_edges(message_pairs)
    graph = dgl.add_self_loop(dgl.graph((source, destination), num_nodes=n))
    return graph, split


def run(args, protocol):
    dataset = "Demo" if args.demo else args.graph_id
    config = deepcopy(protocol["presets"][args.task])
    config.update(protocol["seeds"][args.task]["Grocery" if args.demo else dataset][args.seed])
    local_config = dict(protocol["local_predictor"])
    candidates = protocol["lp_negative_candidates"]
    root = protocol["root_seed"]
    files = input_files(args)
    if args.dry_run:
        return {
            "mode": "configuration only",
            "graph_id": dataset,
            "task": args.task,
            "seed": args.seed,
            "target": args.target,
            "root_seed": root,
            "inputs": {k: str(v) for k, v in files.items()},
            "split": str(args.split) if args.split else "generated",
            "candidates": str(args.candidates) if args.candidates else None,
            "evaluate_test": args.evaluate_test,
            "cme": local_config,
            "settings": config,
        }
    if args.check_data:
        return {"mode": "file checksums only", "sha256": fingerprints(files)}

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.demo:
        local_config.update(maximum_epochs=2, hidden_dim=16)
        config.update(
            pretraining_epochs=2, architecture=dict(hidden_dim=16, graph_dim=8, dropout=0.1)
        )
        config["readout"]["epochs"] = 2
        candidates = 16
        raw_graph, edges, modalities = demo_data()
    else:
        raw_graph, edges, modalities = load_graph(files)
    n = raw_graph.num_nodes()
    pairs = canonical_relations(edges)
    graph, partition = graph_inputs(args, pairs, n, root, dataset)
    graph = graph.to(device)
    features = tuple(values.to(device) for values in modalities)
    sets = node_analysis_sets(
        n, dataset in protocol["analysis_datasets"], stream_seed(root, dataset, "Q3_analysis")
    )
    eligible = torch.from_numpy(sets["gnn_recovery_targets"])
    calibration = torch.from_numpy(sets["scale_calibration"])

    if args.target == "residual":
        folds = crossfit_partition(n, stream_seed(root, dataset, "OOF", args.seed))
        targets = fit_residuals(features, folds, dataset, root, args.seed, local_config)
    else:
        targets = modalities
    if args.task == "nc":
        scales = torch.stack(
            [
                fit_modality_scale(target[calibration], local_config["scale_floor"])
                for target in targets
            ]
        ).to(device)
    else:
        scales = torch.ones(2, device=device)
    embedding = fit_encoder(
        graph,
        torch.cat(features, dim=1),
        [x.to(device) for x in targets],
        scales,
        eligible,
        calibration,
        config,
    )
    readout_input = downstream_features(*features, embedding)

    if args.task == "nc":
        labels = raw_graph.ndata["label"].flatten()
        if len(labels) != n or labels.dtype not in (
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.uint8,
        ):
            raise ValueError("NC requires one integer label per node.")
        classes = 3 if args.demo else protocol["public_num_classes"][dataset]
        metrics = fit_node_readout(
            readout_input,
            labels.long(),
            partition,
            classes,
            config["readout"],
            config["head_seed"],
            embedding.shape[1],
            evaluate_test=args.evaluate_test,
        )
    else:
        train_pairs = pairs[partition["train"]].astype(np.int32)
        adjacency = adjacency_lists(pairs, n)

        def queries(split):
            return make_queries(
                pairs[partition[split]].astype(np.int32),
                adjacency,
                n,
                candidates,
                stream_seed(root, dataset, "LP_candidates_" + split),
                file=args.candidates,
                split=split,
            )

        metrics = fit_link_readout(
            readout_input,
            train_pairs,
            queries("validation"),
            (lambda: queries("test")) if args.evaluate_test else None,
            config,
        )
    return {
        "mode": "synthetic test" if args.demo else "local data",
        "graph_id": dataset,
        "task": args.task,
        "target": args.target,
        "seed": args.seed,
        "target_scales": scales.tolist(),
        **metrics,
    }


def parse_args(protocol, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("nc", "lp"), required=True)
    parser.add_argument("--target", choices=("residual", "full-feature"), default="residual")
    parser.add_argument(
        "--graph-id", default="Grocery", help="Select the split and training preset."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    for name in ("graph", "text", "image"):
        parser.add_argument(f"--{name}-file", type=Path, help=f"Override the local {name} path.")
    parser.add_argument(
        "--split", type=Path, help="Optional NPZ with train, validation and test indices."
    )
    parser.add_argument("--candidates", type=Path, help="Optional NPZ with fixed LP negatives.")
    parser.add_argument("--seed", type=int, choices=range(5), default=0)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo", action="store_true", help="Run a synthetic test with reduced budgets."
    )
    mode.add_argument(
        "--dry-run", action="store_true", help="Print the configuration without opening data."
    )
    mode.add_argument(
        "--check-data", action="store_true", help="Print SHA-256 digests without training."
    )
    parser.add_argument(
        "--evaluate-test", action="store_true", help="Score the held-out split after selection."
    )
    args = parser.parse_args(argv)
    if args.graph_id not in protocol["seeds"][args.task]:
        parser.error(
            f"Available presets for {args.task}: {', '.join(protocol['seeds'][args.task])}"
        )
    if args.candidates and args.task != "lp":
        parser.error("Ranking candidates apply only to LP.")
    if args.demo and any(
        (args.split, args.candidates, args.graph_file, args.text_file, args.image_file)
    ):
        parser.error("The synthetic test takes no external files.")
    return args


def main():
    protocol = load_protocol()
    print(json.dumps(run(parse_args(protocol), protocol), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

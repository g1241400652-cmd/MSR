"""Local graph inputs and optional precomputed splits and ranking candidates."""

import hashlib
from pathlib import Path

import dgl
import numpy as np
import torch

from .protocol import negative_candidates


def input_files(args):
    base = args.data_root / args.graph_id
    return {
        key: getattr(args, key + "_file") or base / name
        for key, name in (("graph", "graph.pt"), ("text", "text.npy"), ("image", "image.npy"))
    }


def fingerprints(files):
    result = {}
    for name, file in files.items():
        with Path(file).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def load_graph(files):
    """Row i of each array corresponds to DGL node i. Preserve the stored edge order."""
    graphs, _ = dgl.load_graphs(str(files["graph"]), [0])
    graph = graphs[0]
    if not graph.is_homogeneous:
        raise ValueError("Expected a homogeneous graph.")
    edges = torch.stack(graph.edges(order="eid")).numpy()
    features = []
    for name in ("text", "image"):
        x = np.load(files[name], allow_pickle=False)
        if (
            x.ndim != 2
            or len(x) != graph.num_nodes()
            or x.shape[1] == 0
            or x.dtype != np.float32
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"{name} must be a finite float32 array with one row per node.")
        features.append(torch.from_numpy(x))
    if features[0].shape != features[1].shape:
        raise ValueError("The two reconstruction heads require equal feature widths.")
    return graph, edges, features


def load_split(file, size):
    """Partition node IDs (NC) or canonical relation indices (LP)."""
    with np.load(file, allow_pickle=False) as arrays:
        parts = {name: arrays[name] for name in ("train", "validation", "test")}
    for ids in parts.values():
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
            raise ValueError("Each split must be a nonempty integer vector.")
    if not np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(size)):
        raise ValueError("Split indices must cover each item exactly once.")
    return {name: ids.astype(np.int64) for name, ids in parts.items()}


def make_queries(pairs, adjacency, n, count, seed, *, file=None, split="validation"):
    """Query each undirected pair from both endpoints. Filter against all known links."""
    positives = np.stack([pairs, pairs[:, ::-1]], axis=1)
    anchors = positives[..., 0].reshape(-1)
    shape = (len(pairs), 2, count)
    if file is None:
        negatives = negative_candidates(anchors, adjacency, n, count, seed)
        return positives, negatives.reshape(shape)
    with np.load(file, allow_pickle=False) as arrays:
        negatives = arrays[split]
    if negatives.shape != shape or negatives.dtype.kind not in "iu":
        raise ValueError(f"Expected an integer candidate array of shape {shape}.")
    for anchor, row in zip(anchors, negatives.reshape(-1, count)):
        selected = set(row.tolist())
        if (
            len(selected) != count
            or min(selected) < 0
            or max(selected) >= n
            or anchor in selected
            or not selected.isdisjoint(adjacency[anchor])
        ):
            raise ValueError("Duplicate, out-of-range or forbidden ranking candidate.")
    return positives, negatives.astype(np.int32)


def demo_data():
    """A synthetic ring with two neighbors in each direction."""
    n = 64
    generator = torch.Generator().manual_seed(17)
    text = torch.randn(n, 8, generator=generator)
    image = 0.8 * text + 0.4 * torch.randn(n, 8, generator=generator)
    x = np.arange(n)
    edges = np.stack([np.tile(x, 2), np.concatenate([(x + 1) % n, (x + 2) % n])])
    graph = dgl.graph((edges[0], edges[1]), num_nodes=n)
    graph.ndata["label"] = text[:, :3].argmax(1)
    return graph, edges, (text, image)

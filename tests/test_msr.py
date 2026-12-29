"""Protocol checks on synthetic inputs only."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from msr import model, protocol, readout
from msr.__main__ import graph_inputs, load_protocol, parse_args, run
from msr.data import demo_data, input_files, load_graph, load_split, make_queries

import dgl
import numpy as np
import torch


class SyntheticTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.manual_seed(7)
        self.cfg = load_protocol()
        self.graph, self.edges, self.x = demo_data()
        self.n = self.graph.num_nodes()
        self.pairs = protocol.canonical_relations(self.edges)

    def test_cme(self):
        groups = protocol.crossfit_partition(self.n, 51)
        ids = [groups[f"predict_{i}"] for i in (0, 1)]
        np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(self.n))
        estimates = [torch.empty_like(x) for x in self.x]
        calls = []
        original = model.fit_predictor

        def observe(x, y, fit, select, seed, config):
            m, fold = divmod(len(calls), 2)
            self.assertIs(x, self.x[1 - m])
            self.assertIs(y, self.x[m])
            self.assertTrue(set(fit.tolist()).isdisjoint(select.tolist()))
            self.assertEqual(set(fit.tolist() + select.tolist()), set(ids[1 - fold]))
            net = original(x, y, fit, select, seed, config)
            with torch.no_grad():
                estimates[m][ids[fold]] = net(x[ids[fold]])
            calls.append(seed)
            return net

        config = dict(self.cfg["local_predictor"], maximum_epochs=2, hidden_dim=16)
        with patch.object(model, "fit_predictor", side_effect=observe):
            targets = model.fit_residuals(self.x, groups, "Demo", 2, 0, config)
        self.assertEqual(len(set(calls)), 4)
        for target, observed, prediction in zip(targets, self.x, estimates):
            self.assertTrue(torch.equal(target, observed - prediction))
            self.assertFalse(target.requires_grad)
            self.assertTrue(
                torch.equal(
                    model.fit_modality_scale(target), target.double().square().mean().sqrt().float()
                )
            )

    def test_joint_mask_means_loss_and_gradients(self):
        x = torch.cat(self.x, 1)
        graph = dgl.add_self_loop(self.graph)
        before = torch.stack(graph.edges()).clone()
        weights = model.original_edge_coefficients(graph)
        ids = torch.tensor([1, 6, 22, 36])
        scales = torch.tensor([1.5, 0.7])
        means = torch.stack([(v[1:] / s).mean(0) for v, s in zip(self.x, scales)])
        net = model.use_stable_convolutions(model.MaskedRecoveryModel(means, 16, 8, 0.0))
        seen = []
        hook = net.encoder.first.register_forward_pre_hook(
            lambda _, args: seen.append(args[1].detach())
        )
        for step in range(2):
            net.zero_grad()
            pred = net.masked_predictions(graph, x, weights, ids)
            if step == 0:
                for p, mean in zip(pred, means):
                    self.assertTrue(torch.equal(p, mean.expand_as(p)))
            err = model.recovery_errors(pred, self.x, scales, ids)
            changed = [v.clone() for v in self.x]
            for v in changed:
                v[0] += 100
            self.assertTrue(torch.equal(err, model.recovery_errors(pred, changed, scales, ids)))
            loss = model.weighted_recovery_loss(err, torch.ones_like(err))
            dev = torch.stack([abs(p - v[ids] / s) for p, v, s in zip(pred, self.x, scales)])
            manual = torch.where(dev <= 1, dev.square() / 2, dev - 0.5).mean()
            torch.testing.assert_close(loss, manual)
            loss.backward()
            for head in (net.text_head, net.image_head):
                self.assertGreater(head.layers[-1].weight.grad.abs().sum().item(), 0)
            if step == 0:
                self.assertTrue(
                    torch.equal(seen[0][ids], net.encoder.mask_token.expand(len(ids), -1))
                )
                keep = torch.ones(self.n, dtype=torch.bool)
                keep[ids] = False
                self.assertTrue(torch.equal(seen[0][keep], x[keep]))
                torch.optim.SGD(net.parameters(), lr=0.1).step()
        self.assertGreater(net.encoder.first.weight.grad.abs().sum().item(), 0)
        self.assertGreater(net.encoder.mask_token.grad.abs().sum().item(), 0)
        self.assertTrue(torch.equal(before, torch.stack(graph.edges())))
        net.encoder.requires_grad_(False).eval()
        embedding = net.encoder(graph, x, weights, None)
        self.assertTrue(torch.equal(seen[-1], x))
        self.assertFalse(embedding.requires_grad)
        hook.remove()

    def test_lp_graph_queries_and_ties(self):
        args = parse_args(self.cfg, ["--task", "lp"])
        graph, parts = graph_inputs(args, self.pairs, self.n, 1, "Demo")
        train = self.pairs[parts["train"]]
        self.assertEqual(len(parts["validation"]), int(len(self.pairs) * 0.1))
        self.assertEqual(len(parts["test"]), int(len(self.pairs) * 0.2))
        actual = torch.stack(graph.edges()).numpy()
        np.testing.assert_array_equal(protocol.canonical_relations(actual), train)
        self.assertEqual(graph.num_edges(), 2 * len(train) + self.n)
        negatives = readout.training_negatives(train, self.n, 5)
        self.assertFalse(set(map(tuple, np.sort(negatives, axis=1))) & set(map(tuple, train)))
        self.assertFalse(np.any(negatives[:, 0] == negatives[:, 1]))
        adj = protocol.adjacency_lists(self.pairs, self.n)
        p = self.pairs[parts["validation"]]
        pos, neg = make_queries(p, adj, self.n, 16, 36)
        np.testing.assert_array_equal(pos[:, 1], pos[:, 0, ::-1])
        for anchor, row in zip(pos[..., 0].flatten(), neg.reshape(-1, 16)):
            self.assertEqual(len(set(row)), 16)
            self.assertTrue(set(row).isdisjoint(adj[anchor] | {anchor}))
        head = readout.UndirectedLinkReadout(8)
        a, b = self.x
        self.assertTrue(torch.equal(head(a, b), head(b, a)))
        self.assertTrue(torch.equal(head(a, b), head.network(a * b).squeeze(-1)))
        metrics = readout.undirected_link_metrics(
            torch.tensor([[1.0, 2.0]]), torch.tensor([[[1.0, 2.0], [0.0, 1.0]]]), k=2
        )
        self.assertAlmostEqual(metrics["mrr"], (1 / 2.5 + 1) / 2)
        self.assertEqual(metrics["hits_at_2"], 0.5)

    def test_nc_standardization_and_scaling(self):
        x = torch.cat((*self.x, self.x[0]), dim=1)
        ids = torch.arange(31)
        mu, sd = readout.standardization_from_training_nodes(x, ids)
        z = readout.node_inputs(x, ids, 8, 1.25)
        raw = (x - mu) / sd
        self.assertTrue(torch.equal(z[:, :-8], raw[:, :-8]))
        self.assertTrue(torch.equal(z[:, -8:], raw[:, -8:] * 1.25))
        metrics = readout.classification_metrics(
            torch.tensor([0, 1, 1]), torch.tensor([0, 0, 1]), 3
        )
        self.assertAlmostEqual(metrics["macro_f1"], 4 / 9)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        eligible = protocol.node_analysis_sets(self.n, True, 11)
        self.assertEqual(len(eligible["analysis"]), int(self.n * 0.1))
        self.assertTrue(set(eligible["analysis"]).isdisjoint(eligible["gnn_recovery_targets"]))
        np.testing.assert_array_equal(
            eligible["scale_calibration"], eligible["gnn_recovery_targets"]
        )

    def test_local_files_and_supplied_splits(self):
        with tempfile.TemporaryDirectory() as folder:
            args = parse_args(self.cfg, ["--task", "lp", "--data-root", folder])
            paths = input_files(args)
            paths["graph"].parent.mkdir()
            dgl.save_graphs(str(paths["graph"]), [self.graph])
            for name, x in zip(("text", "image"), self.x):
                np.save(paths[name], x.numpy())
            g, edges, xs = load_graph(paths)
            np.testing.assert_array_equal(edges, self.edges)
            self.assertTrue(torch.equal(g.ndata["label"], self.graph.ndata["label"]))
            for a, b in zip(xs, self.x):
                self.assertTrue(torch.equal(a, b))
            part = protocol.relation_partition(self.pairs, 101)
            split_file, pool = Path(folder) / "split.npz", Path(folder) / "pool.npz"
            np.savez(split_file, **part)
            supplied = load_split(split_file, len(self.pairs))
            adj = protocol.adjacency_lists(self.pairs, self.n)
            p = self.pairs[supplied["validation"]]
            _, neg = make_queries(p, adj, self.n, 16, 44)
            np.savez(pool, validation=neg)
            _, got = make_queries(p, adj, self.n, 16, 0, file=pool)
            np.testing.assert_array_equal(got, neg)
            neg[0, 0, 0] = p[0, 0]
            np.savez(pool, validation=neg)
            with self.assertRaises(ValueError):
                make_queries(p, adj, self.n, 16, 0, file=pool)
            np.savez(split_file, **dict(part, validation=part["train"]))
            with self.assertRaises(ValueError):
                load_split(split_file, len(self.pairs))

    def test_end_to_end(self):
        for task in ("lp", "nc"):
            args = parse_args(self.cfg, ["--demo", "--task", task])
            result = run(args, self.cfg)
            self.assertNotIn("test", result)
            self.assertEqual(result["mode"], "synthetic test")
            self.assertTrue(all(np.isfinite(list(result["validation"].values()))))
            if task == "lp":
                self.assertEqual(result["target_scales"], [1.0, 1.0])
            else:
                self.assertNotEqual(result["target_scales"], [1.0, 1.0])

"""CPU synthetic tests: data logic, losses, metrics, config, full step+eval.

Run: python -m unittest discover -s tests -v   (from repo root)
"""
import math
import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from recombinase_model.config import TrainConfig, apply_overrides
from recombinase_model.data import ROLE_B, ROLE_P, build_dataset, encode_dna
from recombinase_model.losses import (cluster_supcon_loss, main_ranking_loss,
                                      role_loss, uniformity_loss)
from recombinase_model.metrics import (RankingAccumulator,
                                      enzyme_aggregate_scores,
                                      enzyme_ranking_metrics,
                                      ranking_metrics, space_metrics)
from recombinase_model.train import Trainer

torch.manual_seed(0)


def dna(seed_char: str) -> str:
    return (seed_char * 50)[:50]


def synthetic_rows():
    """3 enzymes; E1 has two train pairs, E2 one train + one val, E3 test-only.

    attB of E1 pair2 equals attP of E1 pair1 (dual-role DNA + shortcut case).
    """
    rows = [
        dict(enzyme_id="E1", attP_seq_50=dna("A"), attB_seq_50=dna("C"),
             source="PASTE_predicted", split="train"),
        dict(enzyme_id="E1", attP_seq_50=dna("G"), attB_seq_50=dna("A"),
             source="PASTE_predicted", split="train"),
        dict(enzyme_id="E2", attP_seq_50=dna("T"), attB_seq_50=dna("C"),
             source="LSR_predicted", split="train"),
        dict(enzyme_id="E2", attP_seq_50=dna("AC"), attB_seq_50=dna("GT"),
             source="LSR_predicted", split="val"),
        dict(enzyme_id="E3", attP_seq_50=dna("AG"), attB_seq_50=dna("CT"),
             source="experimental:X", split="test"),
        dict(enzyme_id="E1", attP_seq_50=dna("CA"), attB_seq_50=dna("TG"),
             source="experimental:X", split="test"),
    ]
    enzyme_ids = ["E1", "E2", "E3"]
    emb = torch.randn(3, 1280).half()
    clusters = {"E1": "c1", "E2": "c1", "E3": "c2"}
    return rows, enzyme_ids, emb, clusters


def tiny_cfg(**kw) -> TrainConfig:
    base = dict(batch_size=4, epochs=1, cnn_channels=16, cnn_blocks=2,
                shared_dim=256, proj_hidden=32, uniformity_sample=3,
                cluster_sample_clusters=1, cluster_sample_per_cluster=2,
                output_dir=tempfile.mkdtemp(), run_name="test",
                space_metrics=False, stratify=False, amp="none",
                grad_checkpointing=False, chunk_size=8)
    base.update(kw)
    return TrainConfig(**base).validate()


class TestData(unittest.TestCase):
    def setUp(self):
        rows, ids, emb, clusters = synthetic_rows()
        self.bundle = build_dataset(rows, ids, emb, clusters, tiny_cfg())

    def test_library_is_train_plus_val(self):
        self.assertEqual(self.bundle.n_entries, 4)  # 3 train + 1 val

    def test_positive_wins_for_val_entry(self):
        # Query attB=C (train): positive enzymes E1 (pair1) and E2.
        # E2's val entry must be positive too (enzyme-positive), E1 both
        # entries positive. Library order = row order.
        qs = self.bundle.queries["train"]
        idx = [i for i, (s, r) in enumerate(zip(qs.seqs, qs.role.tolist()))
               if s == dna("C") and r == ROLE_B][0]
        self.assertEqual(sorted(qs.pos_entries[idx]), [0, 1, 2, 3])

    def test_shortcut_masking(self):
        # Query attP=A: correct-role entries fused with attB partner;
        # E1 pair2 attB == A, so entry 1 masked. It is also positive.
        qs = self.bundle.queries["train"]
        idx = [i for i, (s, r) in enumerate(zip(qs.seqs, qs.role.tolist()))
               if s == dna("A") and r == ROLE_P][0]
        self.assertIn(1, qs.masked_entries[idx])
        self.assertIn(0, qs.pos_entries[idx])

    def test_dual_role_separate_instances(self):
        qs = self.bundle.queries["train"]
        roles = [r for s, r in zip(qs.seqs, qs.role.tolist()) if s == dna("A")]
        self.assertEqual(sorted(roles), [ROLE_P, ROLE_B])

    def test_test_coverage(self):
        # Test queries: E3 positives not in library, E1 positives in library.
        frac = self.bundle.stats["test_positive_in_library_frac"]
        self.assertAlmostEqual(frac, 0.5)

    def test_encode(self):
        x = encode_dna(["ACGTN" + "A" * 45, "M" + "C" * 49], True, 10.0)
        self.assertEqual(x.shape, (2, 6, 50))
        self.assertAlmostEqual(float(x[0, 0, 0]), 1.0)       # A one-hot
        self.assertAlmostEqual(float(x[0, 0, 4]), 0.25)      # N fractional
        self.assertAlmostEqual(float(x[1, 0, 0]), 0.5)       # M = A/C
        self.assertAlmostEqual(float(x[0, 4, 0]), -1.0)      # signed distance
        x4 = encode_dna([dna("A")], False)
        self.assertEqual(x4.shape, (1, 4, 50))


class TestLosses(unittest.TestCase):
    def test_main_loss_forms_finite_and_ordered(self):
        scores = torch.tensor([[0.9, 0.1, 0.0, -0.5],
                               [0.2, 0.8, 0.7, 0.0]])
        pos = torch.tensor([[True, False, False, False],
                            [False, True, True, False]])
        masked = torch.zeros_like(pos)
        for form in ("softplus", "infonce", "hybrid"):
            loss = main_ranking_loss(scores, pos, masked,
                                     tiny_cfg(main_loss=form))
            self.assertTrue(torch.isfinite(loss) and loss >= 0)
        # Perfect separation -> near-zero loss.
        perfect = main_ranking_loss(
            torch.tensor([[1.0, -1.0]]),
            torch.tensor([[True, False]]),
            torch.tensor([[False, False]]), tiny_cfg())
        self.assertLess(float(perfect), 1e-4)
        # Masked positive excluded; query with only masked positive skipped.
        loss = main_ranking_loss(
            torch.tensor([[1.0, 0.0]]), torch.tensor([[True, False]]),
            torch.tensor([[True, False]]), tiny_cfg())
        self.assertEqual(float(loss), 0.0)

    def test_role_loss_target_and_masking(self):
        cfg = tiny_cfg()
        q_p = torch.tensor([[1.0, 0.0]])
        q_b = torch.tensor([[0.0, 1.0]])
        e_p = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        e_b = torch.tensor([[0.6, 0.8], [1.0, 0.0]])
        # Query attP, entry 0: cell0 = qP.Ep = 1 (correct, highest) -> small.
        loss = role_loss(q_p, q_b, e_p, e_b,
                         torch.tensor([0]), torch.tensor([0]),
                         torch.tensor([ROLE_P]),
                         torch.zeros(1, 4, dtype=torch.bool), cfg)
        self.assertLess(float(loss), 0.1)
        # Masking the correct cell skips the pair -> zero.
        mask = torch.tensor([[True, False, False, False]])
        loss = role_loss(q_p, q_b, e_p, e_b,
                         torch.tensor([0]), torch.tensor([0]),
                         torch.tensor([ROLE_P]), mask, cfg)
        self.assertEqual(float(loss), 0.0)

    def test_uniformity_and_cluster(self):
        u = torch.nn.functional.normalize(torch.randn(16, 32), dim=-1)
        self.assertTrue(torch.isfinite(uniformity_loss(u)))
        labels = torch.arange(16) // 4
        loss = cluster_supcon_loss(u, labels, 0.1)
        self.assertTrue(torch.isfinite(loss) and loss > 0)


class TestMetrics(unittest.TestCase):
    def test_ranking_hand_computed(self):
        # Query1: positives at ranks 1 and 3. Query2: positive at rank 2.
        scores = torch.tensor([[3.0, 2.0, 1.0, 0.0],
                               [3.0, 2.0, 1.0, 0.0]])
        pos = torch.tensor([[True, False, True, False],
                            [False, True, False, False]])
        masked = torch.zeros_like(pos)
        partial = ranking_metrics(scores, pos, masked, (1, 5))
        self.assertEqual(partial["n_with_positive"], 2)
        self.assertAlmostEqual(partial["hit@1_sum"], 1.0)
        self.assertAlmostEqual(partial["recall@1_sum"], 0.5)
        self.assertAlmostEqual(partial["rr_sum"], 1.0 + 0.5)
        # AP q1 = (1/1 + 2/3)/2 = 0.8333; q2 = 1/2.
        self.assertAlmostEqual(partial["ap_sum"], 0.8333333 + 0.5, places=5)

    def test_space_metrics_keys(self):
        torch.manual_seed(1)
        centers = torch.randn(4, 16)
        u = torch.cat([centers[i] + 0.05 * torch.randn(20, 16)
                       for i in range(4)])
        labels = [f"c{i // 20}" for i in range(80)] + ["solo"]
        u = torch.cat([u, torch.randn(1, 16)])
        out = space_metrics(u, labels)
        for key in ("cos_gap", "same_cluster_auc", "knn10_same_cluster",
                    "knn10_ceiling", "uniformity", "effective_rank",
                    "silhouette_mean", "nearest_centroid_acc"):
            self.assertIn(key, out)
        self.assertGreater(out["same_cluster_auc"], 0.9)
        self.assertEqual(out["n_singletons"], 1)


class TestConfig(unittest.TestCase):
    def test_overrides(self):
        cfg = apply_overrides(TrainConfig(), [
            "protein_group=esm2", "batch_size=512", "lr=1e-3",
            "distance_channels=false", "ks=1,5,10", "main_loss=infonce"])
        self.assertEqual(cfg.protein_group, "esm2")
        self.assertEqual(cfg.batch_size, 512)
        self.assertAlmostEqual(cfg.lr, 1e-3)
        self.assertFalse(cfg.distance_channels)
        self.assertEqual(cfg.ks, (1, 5, 10))
        with self.assertRaises(ValueError):
            apply_overrides(TrainConfig(), ["nope=1"])
        with self.assertRaises(ValueError):
            apply_overrides(TrainConfig(), ["fusion=bogus"])


class TestAuditFixes(unittest.TestCase):
    """Regression tests for the 2026-12-09 audit fixes."""

    def _trainer(self, **kw):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(**kw)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        return Trainer(cfg, bundle), cfg

    def test_cluster_sampling_no_duplicates_singleton_negative_only(self):
        trainer, _ = self._trainer(cluster_sample_clusters=3,
                                   cluster_sample_per_cluster=4,
                                   cluster_sample_singletons=2)
        # Clusters of size 2, 3, 5 plus two singleton enzymes.
        trainer.cluster_members = [[0, 1], [2, 3, 4], [5, 6, 7, 8, 9]]
        trainer.singleton_enzymes = [10, 11]
        # Identity-like vectors: row value recovers the enzyme index.
        u_enz = torch.arange(12, dtype=torch.float32)[:, None].repeat(1, 4)
        vecs, labels, anchor = trainer._sample_cluster(u_enz)
        enz = vecs[:, 0].int().tolist()
        self.assertEqual(len(enz), len(set(enz)))        # no duplicates
        self.assertEqual(len(enz), 2 + 3 + 4 + 2)         # min(4, size) each
        self.assertEqual(int(anchor.sum()), 2 + 3 + 4)    # singletons no anchor
        sing_labels = labels[~anchor].tolist()
        self.assertEqual(len(sing_labels), 2)
        self.assertEqual(len(set(sing_labels)), 2)        # unique labels
        self.assertTrue(all(lab < 0 for lab in sing_labels))
        # Every anchor has at least one same-label partner in the sample.
        for i in range(len(enz)):
            if anchor[i]:
                self.assertGreater(
                    int((labels == labels[i]).sum()), 1)

    def test_cluster_supcon_singleton_is_negative_only(self):
        # Two same-cluster anchors + one singleton (unique label, no anchor).
        u = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
                         requires_grad=True)
        labels = torch.tensor([0, 0, -1])
        anchor = torch.tensor([True, True, False])
        loss = cluster_supcon_loss(u, labels, 0.1, anchor_mask=anchor)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        # Singleton receives gradient through anchors' denominators
        # (pushed away), despite carrying no anchor term itself.
        self.assertGreater(float(u.grad[2].abs().sum()), 0.0)
        # Singleton must not count as a positive: removing its anchor term
        # is exactly the anchor_mask; with all-anchor the singleton row
        # would be skipped anyway (no positive), giving the same loss.
        loss_all = cluster_supcon_loss(u.detach(), labels, 0.1)
        self.assertAlmostEqual(float(loss.detach()), float(loss_all),
                               places=6)

    def test_uniformity_sampling_without_replacement(self):
        trainer, _ = self._trainer(uniformity_sample=8)
        trainer.train_enzymes = list(range(20))
        u_enz = torch.arange(20, dtype=torch.float32)[:, None].repeat(1, 4)
        for _ in range(5):
            picked = trainer._sample_uniformity(u_enz)[:, 0].int().tolist()
            self.assertEqual(len(picked), 8)
            self.assertEqual(len(set(picked)), 8)         # all distinct

    def test_role_loss_per_entry_weighting(self):
        # Query 0: one positive pair with loss a. Query 1: two positive
        # pairs with loss b each. Per-entry mean = (a + 2b)/3, whereas
        # per-query mean would be (a + b)/2. role_tau=1 for hand computation.
        cfg = tiny_cfg(role_tau=1.0)
        q_p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        q_b = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        # Entry 0: cell0 (correct for attP) = 1, other cells 0.
        # Entry 1: all cells 0.
        e_p = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        e_b = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        loss = role_loss(q_p, q_b, e_p, e_b,
                         pair_query=torch.tensor([0, 1, 1]),
                         pair_entry=torch.tensor([0, 1, 1]),
                         pair_role=torch.tensor([ROLE_P, ROLE_P, ROLE_P]),
                         cell_mask=torch.zeros(3, 4, dtype=torch.bool),
                         cfg=cfg)
        a = math.log(math.e + 3) - 1.0     # CE of [1,0,0,0], target 0
        b = math.log(4.0)                  # CE of [0,0,0,0], target 0
        self.assertAlmostEqual(float(loss), (a + 2 * b) / 3, places=6)
        self.assertNotAlmostEqual(float(loss), (a + b) / 2, places=3)

    def test_partner_dropout_whole_row_mask(self):
        trainer, cfg = self._trainer(partner_dropout=0.5)
        model = trainer.model
        model.train()
        torch.manual_seed(3)
        n = 64
        protein_emb = torch.randn(n, 1280)
        entry_enzyme = torch.arange(n)
        enc = torch.randn(n, 6, 50)
        pos = torch.arange(n)
        gen = torch.Generator().manual_seed(7)
        u_enz, e_p, e_b = model.encode_library(
            protein_emb, entry_enzyme, enc, enc, pos, pos,
            partner_dropout=0.5, generator=gen)
        u = u_enz[entry_enzyme]
        dropped_p = (e_p - u).abs().amax(dim=1) < 1e-6
        dropped_b = (e_b - u).abs().amax(dim=1) < 1e-6
        # Same mask both roles: dropped on P iff dropped on B, row by row.
        self.assertTrue(torch.equal(dropped_p, dropped_b))
        self.assertTrue(0 < int(dropped_p.sum()) < n)     # both kinds occur

    def test_fit_does_not_eval_test_and_evaluate_test_loads_best(self):
        trainer, cfg = self._trainer()
        final = trainer.fit()
        self.assertNotIn("test", final)                   # no auto test eval
        run_dir = os.path.join(cfg.output_dir, cfg.run_name)
        best_path = os.path.join(run_dir, "best_primary.pt")
        self.assertTrue(os.path.exists(best_path))
        self.assertTrue(os.path.exists(os.path.join(run_dir, "last.pt")))
        self.assertFalse(os.path.exists(
            os.path.join(run_dir, "test_metrics.json")))
        # Perturb weights, then explicit test eval must restore best weights.
        with torch.no_grad():
            for p in trainer.model.parameters():
                p.add_(torch.randn_like(p))
        result = trainer.evaluate_test()
        self.assertEqual(result["checkpoint"], best_path)
        self.assertIn("positive_coverage", result)
        for name in ("test_metrics.json", "test_nomatch_scores.npz",
                     "val_nomatch_scores.npz"):
            self.assertTrue(os.path.exists(os.path.join(run_dir, name)), name)
        ckpt = torch.load(best_path, map_location="cpu", weights_only=False)
        for (name, p) in trainer.model.named_parameters():
            self.assertTrue(torch.allclose(p.detach().cpu(),
                                           ckpt["model"][name].cpu()),
                            name)

    def test_resume_restores_rng_state(self):
        trainer, cfg = self._trainer()
        path = trainer.save_checkpoint("rng_test.pt")
        expected_perm = torch.randperm(100, generator=trainer.cpu_gen)
        expected_rand = torch.rand(5, generator=trainer.gen)
        # Scramble RNGs, then resume: sequences must replay identically.
        torch.randperm(1000, generator=trainer.cpu_gen)
        torch.rand(100, generator=trainer.gen)
        trainer.load_checkpoint(path)
        self.assertTrue(torch.equal(
            torch.randperm(100, generator=trainer.cpu_gen), expected_perm))
        self.assertTrue(torch.equal(
            torch.rand(5, generator=trainer.gen), expected_rand))

    def test_space_metrics_empty_cluster_label_guard(self):
        torch.manual_seed(2)
        centers = torch.randn(3, 16)
        u = torch.cat([centers[i] + 0.05 * torch.randn(15, 16)
                       for i in range(3)] + [torch.randn(5, 16)])
        labels = [f"c{i // 15}" for i in range(45)] + [""] * 5
        out = space_metrics(u, labels)
        self.assertEqual(out["n_unlabeled"], 5)
        self.assertEqual(out["n_clusters"], 3)            # "" is not a cluster
        self.assertGreater(out["same_cluster_auc"], 0.9)


class TestUserDecisions20261209(unittest.TestCase):
    """User decisions: averaging switch, early stopping, train-only space
    sampling, matrix-only weight decay, independent RNG streams,
    fusion=none partner skip, fusion_dropout switch, role denominator."""

    def _trainer(self, **kw):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(**kw)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        return Trainer(cfg, bundle), cfg

    def test_loss_averaging_both_modes_hand_computed(self):
        # q0: 1 positive (score 1), negatives 0,0. q1: 2 positives
        # (scores 0,0), negative 1. tau=1 for hand computation.
        scores = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        pos = torch.tensor([[True, False, False], [False, True, True]])
        masked = torch.zeros_like(pos)
        # Softplus terms: q0 softplus(log2 - 1); q1 softplus(1) each.
        a = math.log1p(math.exp(math.log(2) - 1))
        b = math.log1p(math.e)
        for mode, expected in (("per_entry", (a + 2 * b) / 3),
                               ("per_query", (a + b) / 2)):
            loss = main_ranking_loss(
                scores, pos, masked,
                tiny_cfg(tau=1.0, loss_averaging=mode))
            self.assertAlmostEqual(float(loss), expected, places=6, msg=mode)
        # InfoNCE per-query terms, weighted by positive count if per_entry.
        l0 = math.log(math.e + 2) - 1.0
        l1 = math.log(math.e + 2) - math.log(2)
        for mode, expected in (("per_entry", (l0 + 2 * l1) / 3),
                               ("per_query", (l0 + l1) / 2)):
            loss = main_ranking_loss(
                scores, pos, masked,
                tiny_cfg(tau=1.0, main_loss="infonce", loss_averaging=mode))
            self.assertAlmostEqual(float(loss), expected, places=6, msg=mode)
        # Hybrid combines the same averaging scheme.
        loss = main_ranking_loss(
            scores, pos, masked,
            tiny_cfg(tau=1.0, main_loss="hybrid", hybrid_alpha=0.5,
                     loss_averaging="per_entry"))
        self.assertAlmostEqual(
            float(loss), 0.5 * (a + 2 * b) / 3 + 0.5 * (l0 + 2 * l1) / 3,
            places=6)
        # Role loss per_query: (a + b)/2 with the audit-test construction.
        cfg = tiny_cfg(role_tau=1.0, loss_averaging="per_query")
        q_p = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
        q_b = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
        e_p = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
        e_b = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        ra = math.log(math.e + 3) - 1.0
        rb = math.log(4.0)
        loss = role_loss(q_p, q_b, e_p, e_b,
                         pair_query=torch.tensor([0, 1, 1]),
                         pair_entry=torch.tensor([0, 1, 1]),
                         pair_role=torch.tensor([ROLE_P, ROLE_P, ROLE_P]),
                         cell_mask=torch.zeros(3, 4, dtype=torch.bool),
                         cfg=cfg)
        self.assertAlmostEqual(float(loss), (ra + rb) / 2, places=6)
        # Default is per_entry; invalid value rejected.
        self.assertEqual(TrainConfig().loss_averaging, "per_entry")
        self.assertFalse(TrainConfig().dual_gpu)  # dual-T4 opt-in only
        with self.assertRaises(ValueError):
            tiny_cfg(loss_averaging="bogus")

    def test_early_stopping_and_eval_frequency(self):
        trainer, cfg = self._trainer(epochs=10, early_stop_patience=2,
                                     batch_size=2,
                                     stratify=True, space_metrics=True,
                                     stratify_every_epochs=3,
                                     space_every_epochs=2)
        calls = []
        values = iter([0.5, 0.4, 0.4, 0.4, 0.4])
        def fake_eval(split, stratify_on=False, space_on=None):
            calls.append((stratify_on, space_on))
            return {"hit@100": next(values), "hit@10": 0.1, "mrr": 0.1,
                    "role_accuracy": 0.5}
        trainer.evaluate = fake_eval
        final = trainer.fit()
        self.assertEqual(trainer.epoch, 3)          # best ep1 + patience 2
        self.assertEqual(final["best_epoch"], 1)
        self.assertEqual(final["stopped_epoch"], 3)
        self.assertEqual(len(final["history"]), 3)
        self.assertTrue(os.path.exists(
            os.path.join(cfg.output_dir, cfg.run_name, "best_primary.pt")))
        # Stratification every 3 epochs, space metrics every 2.
        self.assertEqual(calls, [(False, False), (False, True),
                                 (True, False)])
        # Patience 0 disables early stopping.
        trainer2, _ = self._trainer(epochs=3, early_stop_patience=0,
                                    batch_size=2)
        vals = iter([0.5, 0.4, 0.3])
        trainer2.evaluate = lambda split, stratify_on=False, space_on=None: {
            "hit@100": next(vals), "hit@10": 0.1, "mrr": 0.1,
            "role_accuracy": 0.5}
        trainer2.fit()
        self.assertEqual(trainer2.epoch, 3)

    def test_space_sampling_train_enzymes_only(self):
        # E4/E5 are val-only enzymes in their own cluster; they must never
        # enter uniformity or cluster sampling.
        rows = [
            dict(enzyme_id="E1", attP_seq_50=dna("A"), attB_seq_50=dna("C"),
                 source="PASTE_predicted", split="train"),
            dict(enzyme_id="E2", attP_seq_50=dna("G"), attB_seq_50=dna("T"),
                 source="PASTE_predicted", split="train"),
            dict(enzyme_id="E4", attP_seq_50=dna("AC"), attB_seq_50=dna("GT"),
                 source="LSR_predicted", split="val"),
            dict(enzyme_id="E5", attP_seq_50=dna("AG"), attB_seq_50=dna("CT"),
                 source="LSR_predicted", split="val"),
        ]
        ids = ["E1", "E2", "E4", "E5"]
        emb = torch.randn(4, 1280).half()
        clusters = {"E1": "c1", "E2": "c1", "E4": "c9", "E5": "c9"}
        cfg = tiny_cfg(uniformity_sample=2, cluster_sample_clusters=4,
                       cluster_sample_per_cluster=4,
                       cluster_sample_singletons=4)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        self.assertEqual(trainer.train_enzymes, [0, 1])
        self.assertEqual(trainer.cluster_members, [[0, 1]])
        self.assertEqual(trainer.singleton_enzymes, [])
        u_enz = torch.arange(4, dtype=torch.float32)[:, None].repeat(1, 4)
        picked = trainer._sample_uniformity(u_enz)[:, 0].int().tolist()
        self.assertEqual(sorted(picked), [0, 1])    # no val enzymes 2,3
        vecs, _labels, _anchor = trainer._sample_cluster(u_enz)
        self.assertTrue(set(vecs[:, 0].int().tolist()) <= {0, 1})

    def test_weight_decay_matrix_weights_only(self):
        trainer, cfg = self._trainer(weight_decay=0.01)
        wd_of = {}
        for group in trainer.optimizer.param_groups:
            for p in group["params"]:
                wd_of[id(p)] = group["weight_decay"]
        named = dict(trainer.model.named_parameters())
        # Every parameter in exactly one group.
        self.assertEqual(len(wd_of), len(named))
        for name, p in named.items():
            if p.ndim >= 2:      # Conv/Linear weight matrices
                self.assertEqual(wd_of[id(p)], 0.01, name)
            else:                # norm weights, biases, alpha scalars
                self.assertEqual(wd_of[id(p)], 0.0, name)
        self.assertEqual(wd_of[id(trainer.model.fuse_p.alpha)], 0.0)
        self.assertEqual(
            wd_of[id(trainer.model.cnn_p.stem.weight)], 0.01)

    def test_rng_streams_independent(self):
        # Interleaving cluster/uniformity sampling must not shift the
        # shuffle or partner-dropout sequences (single-factor ablations).
        trainer_a, _ = self._trainer()
        trainer_b, _ = self._trainer()
        u_enz = torch.randn(3, 16)
        seq_a, seq_b = [], []
        for _ in range(3):
            seq_a.append(torch.randperm(50, generator=trainer_a.shuffle_gen))
            trainer_a._sample_cluster(u_enz)        # extra draws in A only
            trainer_a._sample_uniformity(u_enz)
            seq_a.append(torch.rand(5, generator=trainer_a.dropout_gen))
            seq_b.append(torch.randperm(50, generator=trainer_b.shuffle_gen))
            seq_b.append(torch.rand(5, generator=trainer_b.dropout_gen))
        for x, y in zip(seq_a, seq_b):
            self.assertTrue(torch.equal(x, y))

    def test_fusion_none_skips_partner_cnn_and_fusion_dropout_switch(self):
        trainer, cfg = self._trainer(fusion="none", fusion_dropout=0.37,
                                     proj_dropout=0.11)
        model = trainer.model
        calls = {"n": 0}
        for cnn in (model.cnn_p, model.cnn_b):
            orig = cnn.forward
            def counting(x, orig=orig):
                calls["n"] += 1
                return orig(x)
            cnn.forward = counting
        n = 8
        u_enz, e_p, e_b = model.encode_library(
            torch.randn(n, 1280), torch.arange(n),
            torch.randn(n, 6, 50), torch.randn(n, 6, 50),
            torch.arange(n), torch.arange(n), partner_dropout=0.2)
        self.assertEqual(calls["n"], 0)             # partner CNN not run
        self.assertTrue(torch.equal(e_p, e_b))
        (e_p.sum() + e_b.sum()).backward()
        for p in list(model.proj_p.parameters()) \
                + list(model.proj_b.parameters()):
            self.assertIsNone(p.grad)               # no partner-path grad
        # fusion_dropout is its own switch, independent of proj_dropout.
        trainer2, _ = self._trainer(fusion_dropout=0.37, proj_dropout=0.11)
        mlp_drop = [m for m in trainer2.model.fuse_p.modules()
                    if isinstance(m, torch.nn.Dropout)]
        self.assertEqual([m.p for m in mlp_drop], [0.37])
        trainer3, _ = self._trainer(fusion="gated_attention",
                                    fusion_dropout=0.37)
        self.assertEqual(trainer3.model.fuse_p.drop.p, 0.37)

    def test_role_metrics_denominator_unified(self):
        trainer, _ = self._trainer()
        result = trainer.evaluate("test", space_on=False)
        # Half the test queries have a positive in library (see TestData).
        self.assertAlmostEqual(result["positive_coverage"], 0.5)
        self.assertLess(result["n_with_positive"], result["n_queries"])
        for key in ("role_accuracy", "role_macro_f1", "role_hit@100",
                    "role_accuracy_all", "role_macro_f1_all",
                    "role_hit@100_all"):
            self.assertIn(key, result)


class TestFullStep(unittest.TestCase):
    def test_train_step_and_eval_and_fit(self):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg()
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        qs = bundle.queries["train"]
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        for key in ("loss_total", "loss_main", "loss_role", "loss_uni",
                    "loss_clu"):
            self.assertTrue(torch.isfinite(torch.tensor(log[key])), key)
        val = trainer.evaluate("val")
        self.assertIn("hit@1", val)
        self.assertIn("role_accuracy", val)
        final = trainer.fit()
        self.assertIn("best", final)
        self.assertTrue(os.path.exists(
            os.path.join(cfg.output_dir, cfg.run_name, "last.pt")))

    def test_grad_norms_present_on_logged_step(self):
        # Regression: grad norms were computed on steps where
        # _step_count % 10 == 0 (pre-increment) but fit() logs after the
        # increment, so every log line showed grad={}.
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(log_every_steps=10, grad_norm_every_steps=10)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        trainer._step_count = 9  # next step is logged step 10
        qs = bundle.queries["train"]
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        self.assertEqual(trainer._step_count, 10)
        self.assertTrue(log["grad_norms"])
        for v in log["grad_norms"].values():
            self.assertTrue(math.isfinite(v))

    def test_variants_construct(self):
        rows, ids, emb, clusters = synthetic_rows()
        for kw in (dict(fusion="gated_attention"), dict(fusion="none"),
                   dict(dna_pooling="attention"), dict(dna_pooling="max"),
                   dict(distance_channels=False), dict(shared_dim=512)):
            cfg = tiny_cfg(**kw)
            bundle = build_dataset(rows, ids, emb, clusters, cfg)
            trainer = Trainer(cfg, bundle)
            qs = bundle.queries["train"]
            log = trainer.train_step(qs, list(range(min(4, len(qs)))))
            self.assertTrue(torch.isfinite(torch.tensor(log["loss_total"])),
                            str(kw))


class TestExperiments20261210(unittest.TestCase):
    def _trainer(self, **kw):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(**kw)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        return Trainer(cfg, bundle), cfg, bundle

    def test_train_only_library_excludes_val(self):
        trainer, cfg, bundle = self._trainer(train_library="train_only")
        self.assertEqual(len(trainer.train_entry_idx), 3)
        qs = bundle.queries["train"]
        pos, masked, hard, pq, pe, pr, cm = trainer._batch_tensors(
            qs, list(range(len(qs))), entry_subset=trainer.train_entry_idx)
        self.assertEqual(pos.shape[1], 3)
        self.assertTrue(all(int(e) < 3 for e in pe))
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        self.assertTrue(math.isfinite(log["loss_total"]))
        # Evaluation still full library.
        val = trainer.evaluate("val")
        self.assertIn("hit@100_visible", val)
        self.assertIn("cluster_hit@100", val)
        self.assertIn("per_query", val)

    def test_hard_negative_weight_increases_loss(self):
        scores = torch.tensor([[0.5, 0.4, 0.0]])
        pos = torch.tensor([[True, False, False]])
        masked = torch.zeros_like(pos)
        hard = torch.tensor([[False, True, False]])
        base = main_ranking_loss(scores, pos, masked, tiny_cfg())
        weighted = main_ranking_loss(
            scores, pos, masked, tiny_cfg(hard_negative_weight=2.0),
            hard_neg_mask=hard)
        self.assertGreater(float(weighted), float(base))
        # Mask construction: E1/E2 same cluster c1.
        trainer, cfg, bundle = self._trainer(hard_negative_weight=2.0)
        qs = bundle.queries["train"]
        _, _, hard_mask, *_ = trainer._batch_tensors(
            qs, list(range(len(qs))))
        self.assertTrue(hard_mask.any())

    def test_curriculum_easy_pool_and_relax(self):
        trainer, cfg, bundle = self._trainer(
            curriculum=True, curriculum_easy_epochs=2,
            curriculum_relax_epochs=2, curriculum_easy_quantile=0.5)
        qs = bundle.queries["train"]
        order, stats = trainer.curriculum_order(qs, 1)
        self.assertEqual(len(order), len(qs))
        self.assertLessEqual(stats["eligible"], len(qs))
        self.assertGreaterEqual(stats["mean_identity_sampled"],
                                stats["mean_identity_all"] - 1e-6)
        _, stats3 = trainer.curriculum_order(qs, 3)
        self.assertGreater(stats3["quantile"], 0.5)
        _, stats9 = trainer.curriculum_order(qs, 9)
        self.assertEqual(stats9["eligible"], len(qs))

    def test_init_from_weights_only(self):
        trainer, cfg, bundle = self._trainer()
        trainer.fit()
        ckpt = os.path.join(cfg.output_dir, cfg.run_name, "last.pt")
        cfg2 = tiny_cfg(init_from=ckpt, epochs=1, lr=4e-4)
        trainer2 = Trainer(cfg2, bundle)
        trainer2.fit()
        self.assertEqual(trainer2.epoch, 1)
        self.assertTrue(os.path.exists(os.path.join(
            cfg2.output_dir, cfg2.run_name, "val_per_query_best.npz")))

    def test_nearest_identity_excludes_self(self):
        from recombinase_model.data import nearest_identity
        seqs = [dna("A"), dna("AC"), dna("T")]
        ident = nearest_identity(seqs, seqs, exclude_identical=True)
        self.assertLess(float(ident[0]), 1.0)
        ident2 = nearest_identity(seqs, seqs, exclude_identical=False)
        self.assertAlmostEqual(float(ident2[0]), 1.0)


class TestEnzymeLevelAndNextExperiments20261211(unittest.TestCase):
    """Enzyme-level LME metrics + open-set downweight + pseudo-unseen."""

    def test_enzyme_lme_hand_computed_and_masking(self):
        # Enzyme 0: entries 0,1 scores 0.7,0.0; enzyme 1: entry 2 score 0.5.
        scores = torch.tensor([[0.7, 0.0, 0.5]])
        entry_enzyme = torch.tensor([0, 0, 1])
        masked = torch.zeros(1, 3, dtype=torch.bool)
        agg, enz_masked = enzyme_aggregate_scores(
            scores, entry_enzyme, 2, masked, tau=0.07, method="lme")
        expected = 0.07 * math.log((math.exp(0.7 / 0.07) + 1.0) / 2)
        self.assertAlmostEqual(float(agg[0, 0]), expected, places=5)
        self.assertAlmostEqual(float(agg[0, 1]), 0.5, places=6)
        self.assertFalse(bool(enz_masked.any()))
        # Max method and all-masked enzyme.
        agg_max, _ = enzyme_aggregate_scores(
            scores, entry_enzyme, 2, masked, method="max")
        self.assertAlmostEqual(float(agg_max[0, 0]), 0.7, places=6)
        masked2 = torch.tensor([[True, True, False]])
        agg2, enz_masked2 = enzyme_aggregate_scores(
            scores, entry_enzyme, 2, masked2, method="lme")
        self.assertTrue(bool(enz_masked2[0, 0]))
        self.assertFalse(bool(enz_masked2[0, 1]))

    def test_enzyme_ranking_beats_entry_when_same_enzyme_floods(self):
        # Positive enzyme 1 has one entry ranked below 3 entries of enzyme 0:
        # entry hit@1=0 but enzyme hit@1... enzyme0 LME > enzyme1, so use
        # hit@2: entry-level top2 all enzyme0 (miss), enzyme top2 hits.
        scores = torch.tensor([[0.9, 0.89, 0.88, 0.5]])
        pos = torch.tensor([[False, False, False, True]])
        masked = torch.zeros_like(pos)
        entry_enzyme = torch.tensor([0, 0, 0, 1])
        entry = ranking_metrics(scores, pos, masked, (2,))
        enz = enzyme_ranking_metrics(scores, pos, masked, entry_enzyme, 2,
                                     (2,))
        self.assertEqual(entry["hit@2_sum"], 0.0)
        self.assertEqual(enz["hit@2_sum"], 1.0)
        acc = RankingAccumulator((2,), prefix="enz_")
        acc.add(enz)
        self.assertIn("enz_hit@2", acc.summary())

    def test_open_set_downweight_reduces_loss(self):
        scores = torch.tensor([[0.5, 0.49, 0.0]])
        pos = torch.tensor([[True, False, False]])
        masked = torch.zeros_like(pos)
        same = torch.tensor([[False, True, False]])
        base = main_ranking_loss(scores, pos, masked, tiny_cfg(),
                                 hard_neg_mask=same)
        down = main_ranking_loss(
            scores, pos, masked,
            tiny_cfg(same_cluster_neg_weight=0.25), hard_neg_mask=same)
        up = main_ranking_loss(
            scores, pos, masked, tiny_cfg(hard_negative_weight=2.0),
            hard_neg_mask=same)
        self.assertLess(float(down), float(base))
        self.assertGreater(float(up), float(base))
        # Mask is built when only downweighting is on (hard weight = 1).
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(same_cluster_neg_weight=0.25)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        qs = bundle.queries["train"]
        _, _, hard_mask, *_ = trainer._batch_tensors(
            qs, list(range(len(qs))))
        self.assertTrue(hard_mask.any())

    def test_pseudo_unseen_step_and_eval_enzyme_keys(self):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(pseudo_unseen_rate=0.5, train_library="train_only",
                       primary_metric="enz_hit@100")
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        qs = bundle.queries["train"]
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        self.assertTrue(math.isfinite(log["loss_total"]))
        val = trainer.evaluate("val")
        for key in ("hit@100", "enz_hit@100", "enz_hit@10", "enz_mrr",
                    "enz_median_rank", "enz_positive_coverage"):
            self.assertIn(key, val)
        with self.assertRaises(ValueError):
            tiny_cfg(pseudo_unseen_rate=1.0).validate()
        with self.assertRaises(ValueError):
            tiny_cfg(same_cluster_neg_weight=0.0).validate()
        with self.assertRaises(ValueError):
            tiny_cfg(primary_metric="bogus").validate()

    def test_pure_protein_aux_step(self):
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(pure_protein_aux_weight=0.2,
                       train_library="train_only")
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        qs = bundle.queries["train"]
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        self.assertTrue(math.isfinite(log["loss_total"]))
        self.assertIn("loss_pure", log)
        self.assertGreater(log["loss_pure"], 0.0)
        # Enzyme-level dedup: train library has 3 entries but only 2
        # unique enzymes (E1 x2, E2 x1) -> 2 pure candidates. Query
        # attP=A (positive E1, whose pair2 partner attB == A is
        # shortcut-masked at entry level) keeps E1 positive and unmasked
        # here: pure protein carries no partner, nothing leaks.
        cand, pos_pure, masked_pure, hard_pure = \
            trainer._pure_batch_tensors(qs, list(range(len(qs))),
                                        train_only=True)
        self.assertEqual(len(cand), 2)
        self.assertFalse(bool(masked_pure.any()))
        row = [i for i, (s, r) in enumerate(zip(qs.seqs, qs.role.tolist()))
               if s == dna("A") and r == ROLE_P][0]
        self.assertEqual(int(pos_pure[row].sum()), 1)
        # Same-cluster negative E2 (cluster c1, like E1) is hard-flagged
        # only when same-cluster weighting is active.
        cfg_hard = tiny_cfg(pure_protein_aux_weight=0.2,
                            train_library="train_only",
                            hard_negative_weight=2.0)
        trainer_hard = Trainer(cfg_hard, bundle)
        _, _, _, hard_pure = trainer_hard._pure_batch_tensors(
            qs, list(range(len(qs))), train_only=True)
        self.assertEqual(int(hard_pure[row].sum()), 1)
        self.assertEqual(int(hard_pure[row][pos_pure[row]].sum()), 0)
        # Off by default: pure term contributes exactly nothing.
        cfg_off = tiny_cfg(train_library="train_only")
        trainer_off = Trainer(cfg_off, bundle)
        log_off = trainer_off.train_step(qs, list(range(min(4, len(qs)))))
        self.assertEqual(log_off["loss_pure"], 0.0)
        with self.assertRaises(ValueError):
            tiny_cfg(pure_protein_aux_weight=-0.1).validate()

    def test_region_rerank_zero_init_and_step(self):
        from recombinase_model.model import REGION_BOUNDS, RetrievalModel
        # Bounds are the preregistered center-aligned 5 regions, covering
        # the full 50 bp window without gaps.
        self.assertEqual(REGION_BOUNDS,
                         ((0, 15), (15, 22), (22, 28), (28, 35), (35, 50)))
        rows, ids, emb, clusters = synthetic_rows()
        cfg = tiny_cfg(region_rerank=True, region_dim=64,
                       train_library="train_only",
                       hard_negative_weight=1.0,
                       same_cluster_neg_weight=0.25)
        bundle = build_dataset(rows, ids, emb, clusters, cfg)
        trainer = Trainer(cfg, bundle)
        model = trainer.model
        # Alpha zero-init: residual is an exact no-op at construction.
        self.assertEqual(float(model.region_alpha), 0.0)
        q_regions = torch.randn(3, 5, 64)
        q_regions = torch.nn.functional.normalize(q_regions, dim=-1)
        p_regions = torch.nn.functional.normalize(
            torch.randn(7, 5, 64), dim=-1)
        residual = model.region_residual(q_regions, p_regions)
        self.assertEqual(residual.shape, (3, 7))
        self.assertTrue(bool((residual == 0).all()))
        pairs = model.region_residual_pairs(q_regions, q_regions)
        self.assertTrue(bool((pairs == 0).all()))
        # Nonzero alpha: residual = alpha * sum_i w_i cos, hand-checked.
        with torch.no_grad():
            model.region_alpha.fill_(0.3)
            model.region_w.copy_(torch.tensor([1., 2., 3., 4., 5.]))
        expected = 0.3 * sum(
            w * (q_regions[:, i] @ p_regions[:, i].T)
            for i, w in enumerate([1., 2., 3., 4., 5.]))
        self.assertTrue(torch.allclose(
            model.region_residual(q_regions, p_regions), expected,
            atol=1e-6))
        with torch.no_grad():
            model.region_alpha.zero_()
            model.region_w.fill_(1.0)
        # Region vectors from encode paths: shapes + unit norm per region.
        model.eval()
        with torch.no_grad():
            q_p, q_b, qr_p, qr_b = model.encode_queries(
                trainer.encoded_dna[:4])
            _u, _ep, _eb, rp_entry, rb_entry, drop = model.encode_library(
                trainer.protein_emb, trainer.entry_enzyme,
                trainer.partner_attp_enc, trainer.partner_attb_enc,
                trainer.entry_attp_pos, trainer.entry_attb_pos,
                partner_dropout=0.0)
        self.assertEqual(qr_p.shape, (4, 5, 64))
        self.assertEqual(rp_entry.shape, (bundle.n_entries, 5, 64))
        self.assertEqual(rb_entry.shape, (bundle.n_entries, 5, 64))
        self.assertFalse(bool(drop.any()))
        norms = qr_p.norm(dim=-1)
        self.assertTrue(torch.allclose(
            norms, torch.ones_like(norms), atol=1e-5))
        # Full train step + val eval run and stay finite; alpha is logged
        # and receives gradient (it is the first thing that can move).
        qs = bundle.queries["train"]
        log = trainer.train_step(qs, list(range(min(4, len(qs)))))
        self.assertTrue(math.isfinite(log["loss_total"]))
        self.assertIn("region_alpha", log)
        self.assertEqual(len(log["region_w"]), 5)
        val = trainer.evaluate("val")
        self.assertIn("hit@100", val)
        # Default off: no region modules, anchor encode arity preserved.
        cfg_off = tiny_cfg()
        self.assertFalse(cfg_off.region_rerank)
        model_off = RetrievalModel(cfg_off)
        self.assertIsNone(model_off.region_p)
        self.assertEqual(len(model_off.encode_queries(
            trainer.encoded_dna[:2])), 2)
        with self.assertRaises(ValueError):
            tiny_cfg(region_dim=0).validate()


if __name__ == "__main__":
    unittest.main()

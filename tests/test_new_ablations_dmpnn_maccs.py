"""Unit tests for `experiments.ablations_dmpnn_maccs.new_ablations` (no training runs)."""

import json
import os
import sys
import tempfile
import types
import unittest

import pandas as pd
import torch

# Allow unit tests to run in environments without RDKit (e.g. local Windows Python)
# while still using real RDKit when installed (e.g. DGX).
try:
    import rdkit  # noqa: F401
except ImportError:
    _rdkit = types.ModuleType("rdkit")
    _rdkit.__path__ = []
    _chem = types.ModuleType("rdkit.Chem")
    _chem.__path__ = []
    _chem.AllChem = types.ModuleType("rdkit.Chem.AllChem")
    _chem.Descriptors = types.ModuleType("rdkit.Chem.Descriptors")
    _chem.MACCSkeys = types.ModuleType("rdkit.Chem.MACCSkeys")
    _chem.rdMolDescriptors = types.ModuleType("rdkit.Chem.rdMolDescriptors")
    _rdchem = types.ModuleType("rdkit.Chem.rdchem")
    _rdchem.Mol = object
    _rdlogger = types.ModuleType("rdkit.RDLogger")
    _rdlogger.DisableLog = lambda *a, **kw: None
    _datastructs = types.ModuleType("rdkit.DataStructs")
    _rdkit.Chem = _chem
    _rdkit.RDLogger = _rdlogger
    _rdkit.DataStructs = _datastructs
    sys.modules["rdkit"] = _rdkit
    sys.modules["rdkit.Chem"] = _chem
    sys.modules["rdkit.Chem.AllChem"] = _chem.AllChem
    sys.modules["rdkit.Chem.Descriptors"] = _chem.Descriptors
    sys.modules["rdkit.Chem.MACCSkeys"] = _chem.MACCSkeys
    sys.modules["rdkit.Chem.rdMolDescriptors"] = _chem.rdMolDescriptors
    sys.modules["rdkit.Chem.rdchem"] = _rdchem
    sys.modules["rdkit.RDLogger"] = _rdlogger
    sys.modules["rdkit.DataStructs"] = _datastructs

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.ablations_dmpnn_maccs import variants as base_variants
from experiments.ablations_dmpnn_maccs.new_ablations import collect as new_collect
from experiments.ablations_dmpnn_maccs.new_ablations import ensemble as new_ensemble
from experiments.ablations_dmpnn_maccs.new_ablations import prior_lookup as new_prior
from experiments.ablations_dmpnn_maccs.new_ablations import run_seeds as new_run_seeds
from experiments.ablations_dmpnn_maccs.new_ablations import variants as V
from experiments.encoder_comparison.data import SplitPaths
from experiments.encoder_comparison.families import Cell
from experiments.encoder_comparison.run_grid import build_model, make_config
from src.utils import seed_everything


class _DummySeqEncoder(torch.nn.Module):
    """Lightweight D-MPNN stand-in matching CheMeleon's 2048-d sequence interface."""

    is_sequence_capable = True
    output_dim = 2048

    def encode(self, smiles_batch):
        b = len(smiles_batch)
        tok = torch.ones(b, 2, self.output_dim)
        pool = torch.ones(b, self.output_dim)
        mask = torch.zeros(b, 2, dtype=torch.bool)
        return tok, pool, mask


def _build_dummy_full_model(seed: int = 42):
    seed_everything(seed)
    paths = SplitPaths(None, "api_cluster")
    cell = Cell("dmpnn", "maccs", block="fp_secondary")
    cfg = make_config(cell, paths, seed, "cpu", 1)
    enc = _DummySeqEncoder()
    dummy_sec = types.SimpleNamespace(dim=167)
    return build_model(cfg, cell, enc, None, dummy_sec)


def _dummy_batch(batch_size: int = 4):
    return {
        "api_smiles": ["CC(=O)O"] * batch_size,
        "exc_smiles": ["O"] * batch_size,
        "exc_available": torch.ones(batch_size),
        "api_primary": torch.zeros(batch_size, 0),
        "exc_primary": torch.zeros(batch_size, 0),
        "api_prim_avail": torch.ones(batch_size),
        "exc_prim_avail": torch.ones(batch_size),
        "api_secondary": torch.zeros(batch_size, 167),
        "exc_secondary": torch.zeros(batch_size, 167),
        "api_pgb_desc": torch.zeros(batch_size, 12),
        "exc_pgb_desc": torch.zeros(batch_size, 12),
        "api_pgb_desc_norm": torch.zeros(batch_size, 12),
        "exc_pgb_desc_norm": torch.zeros(batch_size, 12),
        "api_salt": torch.zeros(batch_size, 8),
        "exc_salt": torch.zeros(batch_size, 8),
        "api_flags": torch.zeros(batch_size, 18),
        "exc_flags": torch.zeros(batch_size, 18),
        "prior_vec": torch.full((batch_size, 5), 0.2),
        "mech_flags": torch.zeros(batch_size, 5),
    }


class TestNewAblationsDmpnnMaccs(unittest.TestCase):

    def test_base_plan_untouched(self):
        """Extending new_ablations must not mutate base variants.PLAN."""
        self.assertNotIn("ablation_1", base_variants.PLAN)
        self.assertNotIn("ablation_1", base_variants.DESIGNS)

    def test_ablation_1_registration_and_parsing(self):
        """ablation_1 must be in PLAN and expand to ['no_bilinear', 'no_mech']."""
        self.assertIn("ablation_1", V.PLAN)
        self.assertEqual(V.parse_ablation("ablation_1"), ["no_bilinear", "no_mech"])
        self.assertTrue(V.weight_paired("ablation_1"))
        self.assertEqual(V.build_settings("ablation_1"), {})
        self.assertIn("no_bilinear", V.describe("ablation_1"))
        self.assertIn("no_mech", V.describe("ablation_1"))

        with self.assertRaises(ValueError):
            V.parse_ablation("unknown_ablation_xyz")
        with self.assertRaises(ValueError):
            V.parse_ablation("full+ablation_1")

    def test_ablation_1_structure_weights_and_forward_backward(self):
        """ablation_1 cuts U, V, gate, bilinear MLP cols (16), and mech MLP cols (5) in-place."""
        full_model = _build_dummy_full_model(seed=42)
        abl_model = _build_dummy_full_model(seed=42)
        abl_model = V.apply_ablation(abl_model, "ablation_1")

        # Head structural assertions
        head = abl_model.head
        self.assertFalse(hasattr(head, "U"))
        self.assertFalse(hasattr(head, "V"))
        self.assertFalse(hasattr(head, "gate"))
        self.assertTrue(hasattr(head, "prior_trust_mlp"))
        self.assertFalse(head.use_bilinear)
        self.assertFalse(head.use_gate)
        self.assertEqual(head.bilinear_dim, 0)
        self.assertEqual(head.mech_cols, [])
        self.assertEqual(head.prior_cols, [0, 1, 2, 3, 4])

        # Full mlp[0] is 410 = 4*96 + 16 (bilinear) + 5 (prior) + 5 (mech)
        # After ablation_1: 410 - 16 - 5 = 389
        self.assertEqual(full_model.head.mlp[0].in_features, 410)
        self.assertEqual(head.mlp[0].in_features, 389)

        # Parameter count check:
        # no_bilinear cuts U(96*16) + V(96*16) + gate(46*32+32 + 32*16+16) + 16*128 = 7152
        # no_mech additionally cuts 5*128 = 640 from mlp[0] -> total cut = 7792
        full_params = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
        abl_params = sum(p.numel() for p in abl_model.parameters() if p.requires_grad)
        self.assertEqual(full_params - abl_params, 7792)

        # Weight-pairing check: all retained tensors must match full_model exactly
        full_sd = full_model.state_dict()
        abl_sd = abl_model.state_dict()
        for k, tensor in abl_sd.items():
            if k == "head.mlp.0.weight":
                # Kept columns are [0:384] (pair 4d) and [400:405] (prior 5-D)
                expected = torch.cat([full_sd[k][:, :384], full_sd[k][:, 400:405]], dim=1)
                self.assertTrue(torch.equal(tensor, expected), f"Mismatch in {k}")
            else:
                self.assertTrue(torch.equal(tensor, full_sd[k]), f"Mismatch in {k}")

        # Forward + backward pass on dummy batch
        abl_model.train()
        batch = _dummy_batch(batch_size=4)
        logits = abl_model(batch)
        self.assertEqual(logits.shape, (4,))
        self.assertTrue(torch.isfinite(logits).all())
        loss = logits.sum()
        loss.backward()
        self.assertIsNotNone(head.mlp[0].weight.grad)
        self.assertIsNotNone(head.prior_trust_mlp[0].weight.grad)

    def test_run_seeds_queue(self):
        """Queue builder validates ablation_1 and expands over requested seeds."""
        q = new_run_seeds.build_queue(["ablation_1"], [42, 43, 44])
        self.assertEqual(q, [("ablation_1", 42), ("ablation_1", 43), ("ablation_1", 44)])

    def test_collect_synthetic_summary(self):
        """Collector computes MCC-primary stats and '|'-separated heldout counts cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            base_runs = os.path.join(tmp, "base_runs")
            base_sealed = os.path.join(tmp, "base_sealed")
            new_runs = os.path.join(tmp, "new_runs")
            new_sealed = os.path.join(tmp, "new_sealed")
            out_root = os.path.join(tmp, "out")

            for seed, mcc_full, mcc_a1, ho_full, ho_a1 in [
                (42, 0.68, 0.69, 17, 18),
                (43, 0.67, 0.68, 17, 17),
                (44, 0.68, 0.67, 19, 19),
                (45, 0.66, 0.68, 18, 18),
                (46, 0.62, 0.65, 15, 17),
            ]:
                for root_r, root_s, name, mcc, ho in [
                    (base_runs, base_sealed, "full", mcc_full, ho_full),
                    (new_runs, new_sealed, "ablation_1", mcc_a1, ho_a1),
                ]:
                    rd = os.path.join(root_r, f"{name}_seed{seed}")
                    sd = os.path.join(root_s, f"{name}_seed{seed}")
                    os.makedirs(rd, exist_ok=True)
                    os.makedirs(sd, exist_ok=True)
                    with open(os.path.join(rd, "COMPLETE"), "w") as f:
                        f.write("COMPLETE\n")
                    with open(os.path.join(rd, "val_metrics.json"), "w") as f:
                        json.dump({
                            "mcc": mcc, "pr_auc": 0.72, "roc_auc": 0.93,
                            "f1": 0.67, "precision": 0.85, "recall": 0.56,
                            "accuracy": 0.95, "correct": 737, "fp": 7, "fn": 30,
                        }, f)
                    with open(os.path.join(rd, "run_info.json"), "w") as f:
                        json.dump({"parameters_trainable": 1358219 if name == "ablation_1" else 1366011}, f)
                    pd.DataFrame({
                        "label": [1, 0, 1, 0],
                        "probability": [0.9, 0.1, 0.8, 0.2],
                    }).to_csv(os.path.join(rd, "predictions_val.csv"), index=False)
                    with open(os.path.join(sd, "heldout_metrics.json"), "w") as f:
                        json.dump({"correct": ho, "tp": ho - 12, "tn": 12}, f)
                    pd.DataFrame({
                        "label": [1, 0],
                        "probability": [0.9, 0.1],
                    }).to_csv(os.path.join(sd, "predictions_heldout.csv"), index=False)

            df = new_collect.collect(
                ablations=["ablation_1"],
                reveal_heldout=True,
                base_runs_root=base_runs,
                base_sealed_root=base_sealed,
                new_runs_root=new_runs,
                new_sealed_root=new_sealed,
                out_root=out_root,
            )
            self.assertEqual(len(df), 2)
            row_a1 = df[df["ablation"] == "ablation_1"].iloc[0]
            self.assertEqual(row_a1["ho"], "18|17|19|18|17")
            self.assertAlmostEqual(row_a1["d_mcc"], 0.012, places=6)
            self.assertTrue(os.path.exists(os.path.join(out_root, "summary_mcc_primary.csv")))
            self.assertTrue(os.path.exists(os.path.join(out_root, "summary_mcc_primary.md")))

    def test_load_packaged_ablation_1_ensemble(self):
        """Packaged ablation_1 5-seed ensemble bundle loads and runs forward/predict."""
        bundle_path = os.path.join(
            PROJECT_ROOT, "checkpoints", "ablations_dmpnn_maccs", "new_ablations",
            "ablation_1_5seeds_ensemble", "ensemble_model.pt",
        )
        if not os.path.exists(bundle_path):
            self.skipTest("ablation_1_5seeds_ensemble bundle not built")

        ens, bundle = new_ensemble.load_ensemble_bundle(bundle_path, _DummySeqEncoder(), device="cpu")
        self.assertEqual(bundle["ablation"], "ablation_1")
        self.assertEqual(bundle["seeds"], [42, 43, 44, 45, 46])
        self.assertEqual(len(ens.models), 5)

        batch = _dummy_batch(batch_size=3)
        with torch.no_grad():
            member_probs = ens.forward_member_probs(batch)
            mean_probs, preds = ens.predict(batch)
        self.assertEqual(member_probs.shape, (5, 3))
        self.assertEqual(mean_probs.shape, (3,))
        self.assertEqual(preds.shape, (3,))
        self.assertTrue(((mean_probs >= 0.0) & (mean_probs <= 1.0)).all())

    def test_no_family_registration_and_model_identity(self):
        """no_family is in PLAN, sets prior_lookup='no_family', and keeps full model weights."""
        self.assertIn("no_family", V.PLAN)
        self.assertEqual(V.parse_ablation("no_family"), ["no_family"])
        self.assertEqual(V.build_settings("no_family"), {"prior_lookup": "no_family"})
        self.assertTrue(V.weight_paired("no_family"))
        self.assertEqual(
            new_run_seeds.build_queue(["no_family"], [42, 43, 44, 45, 46]),
            [("no_family", s) for s in [42, 43, 44, 45, 46]],
        )

        full_model = _build_dummy_full_model(seed=42)
        nf_model = new_ensemble._build_ablation_skeleton("no_family", _DummySeqEncoder())
        self.assertEqual(
            sum(p.numel() for p in full_model.parameters() if p.requires_grad),
            sum(p.numel() for p in nf_model.parameters() if p.requires_grad),
        )

    def test_no_family_3level_lookup_and_row_alignment(self):
        """NoFamilyPriorTable skips family match and leave_cluster_out_priors preserves row order."""
        # Train table has two excipients in non-sorted cluster order:
        # cluster 511: exc_A (2 positives -> high rate)
        # cluster 510: exc_B (2 negatives -> low rate)
        train_df = pd.DataFrame({
            "Excipient_Smiles": ["EXC_A", "EXC_B", "EXC_A", "EXC_B"],
            "Outcome1": [1, 0, 1, 0],
            "cluster_id": [511, 510, 511, 510],
        })

        # Mock canonicalizer, hydrate-stripper, and Morgan-512 Tanimoto so test runs with or without RDKit
        orig_canon = new_prior._canonical_stereo_blind
        orig_morgan = new_prior._morgan512
        orig_pgb_canon = sys.modules["src.pgb_prior"]._canonical_stereo_blind
        orig_pgb_strip = sys.modules["src.pgb_prior"]._strip_hydrates_solvents
        orig_pgb_morgan = sys.modules["src.pgb_prior"]._morgan512
        orig_tanimoto = getattr(new_prior.DataStructs, "TanimotoSimilarity", None)

        fp_map = {
            "EXC_A": {1, 2, 3, 4, 5},
            "EXC_A.O": {1},                 # hydrate: same family as EXC_A, but low Tanimoto (1/5 = 0.2 < 0.6)
            "EXC_A_SIM": {1, 2, 3, 4},      # similar: Tanimoto = 4/5 = 0.8 >= 0.6
            "EXC_B": {10, 11, 12, 13},
            "EXC_UNSEEN": {99},
        }
        try:
            canon_fn = lambda s: s
            strip_fn = lambda s: s.split(".")[0]
            morgan_fn = lambda s: fp_map.get(s)
            tanimoto_fn = lambda a, b: len(a & b) / len(a | b)

            new_prior._canonical_stereo_blind = canon_fn
            new_prior._morgan512 = morgan_fn
            sys.modules["src.pgb_prior"]._canonical_stereo_blind = canon_fn
            sys.modules["src.pgb_prior"]._strip_hydrates_solvents = strip_fn
            sys.modules["src.pgb_prior"]._morgan512 = morgan_fn
            new_prior.DataStructs.TanimotoSimilarity = tanimoto_fn

            tbl = new_prior.NoFamilyPriorTable(global_rate=0.0996)
            tbl.fit(train_df)

            # Level 1: Exact match (p_family set to p_exact, unseen=0.0)
            res_exact = tbl.lookup("EXC_A")
            expected_a = (2 + 4 * 0.0996) / (2 + 4)
            self.assertAlmostEqual(res_exact["p_exact"], expected_a, places=6)
            self.assertAlmostEqual(res_exact["p_family"], expected_a, places=6)
            self.assertEqual(res_exact["unseen"], 0.0)

            # Level 2 skipped: EXC_A.O shares family with EXC_A but Tanimoto is 0.2 < 0.6 -> Global fallback!
            res_hyd = tbl.lookup("EXC_A.O")
            self.assertAlmostEqual(res_hyd["p_exact"], 0.0996, places=6)
            self.assertEqual(res_hyd["unseen"], 1.0)

            # Level 2 (new level 2): Morgan-512 nearest neighbour with Tanimoto = 0.8 >= 0.6
            res_nn = tbl.lookup("EXC_A_SIM")
            self.assertAlmostEqual(res_nn["p_exact"], expected_a, places=6)
            self.assertEqual(res_nn["unseen"], 0.0)

            # Level 3: Unseen -> Global fallback
            res_unseen = tbl.lookup("EXC_UNSEEN")
            self.assertAlmostEqual(res_unseen["p_exact"], 0.0996, places=6)
            self.assertEqual(res_unseen["unseen"], 1.0)

            # Row alignment test: cluster 511 only has EXC_A, cluster 510 only has EXC_B.
            # Leaving out cluster 511 -> EXC_A becomes unseen (0.0996); leaving out cluster 510 -> EXC_B unseen (0.0996).
            # Add one shared EXC_A in cluster 510 with Outcome1=0 so EXC_A differs by cluster!
            unsorted_df = pd.DataFrame({
                "Excipient_Smiles": ["EXC_A", "EXC_B", "EXC_A", "EXC_B"],
                "Outcome1": [1, 0, 0, 0],
                "cluster_id": [511, 510, 510, 511],
            })
            priors = new_prior.leave_cluster_out_priors(unsorted_df, global_rate=0.25, lookup="no_family")
            # Row 0 (cluster 511, EXC_A) sees only cluster 510's EXC_A (0/1 pos): (0 + 4*0.25)/(1+4) = 0.20
            # Row 2 (cluster 510, EXC_A) sees only cluster 511's EXC_A (1/1 pos): (1 + 4*0.25)/(1+4) = 0.40
            self.assertAlmostEqual(float(priors[0][0]), 0.20, places=6)
            self.assertAlmostEqual(float(priors[2][0]), 0.40, places=6)
        finally:
            new_prior._canonical_stereo_blind = orig_canon
            new_prior._morgan512 = orig_morgan
            sys.modules["src.pgb_prior"]._canonical_stereo_blind = orig_pgb_canon
            sys.modules["src.pgb_prior"]._strip_hydrates_solvents = orig_pgb_strip
            sys.modules["src.pgb_prior"]._morgan512 = orig_pgb_morgan
            if orig_tanimoto is None:
                delattr(new_prior.DataStructs, "TanimotoSimilarity")
            else:
                new_prior.DataStructs.TanimotoSimilarity = orig_tanimoto

    def test_ablation_2_registration_and_structure(self):
        """ablation_2 combines ablation_1 (no_bilinear + no_mech) with no_family."""
        self.assertIn("ablation_2", V.PLAN)
        self.assertEqual(V.parse_ablation("ablation_2"), ["no_bilinear", "no_mech", "no_family"])
        self.assertEqual(V.build_settings("ablation_2"), {"prior_lookup": "no_family"})
        self.assertTrue(V.weight_paired("ablation_2"))
        self.assertEqual(
            new_run_seeds.build_queue(["ablation_2"], [42, 43, 44, 45, 46]),
            [("ablation_2", s) for s in [42, 43, 44, 45, 46]],
        )

        full_model = _build_dummy_full_model(seed=42)
        a2_model = new_ensemble._build_ablation_skeleton("ablation_2", _DummySeqEncoder())
        full_params = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
        a2_params = sum(p.numel() for p in a2_model.parameters() if p.requires_grad)
        self.assertEqual(full_params - a2_params, 7792)
        self.assertEqual(a2_model.head.mlp[0].in_features, 389)
        self.assertFalse(a2_model.head.use_bilinear)
        self.assertFalse(a2_model.head.use_gate)
        self.assertEqual(a2_model.head.mech_cols, [])

        a2_model.eval()
        with torch.no_grad():
            logits = a2_model(_dummy_batch(batch_size=3))
        self.assertEqual(logits.shape, (3,))
        self.assertTrue(torch.isfinite(logits).all())

    def test_ablation_3_4_5_registration_and_structure(self):
        """ablation_3/4/5 progressively remove salt, desc, and flags with clean forward/backward."""
        expected = [
            ("ablation_3", ["no_bilinear", "no_mech", "no_family", "no_salt"], 200, True, True),
            ("ablation_4", ["no_bilinear", "no_mech", "no_family", "no_salt", "no_desc"], 176, False, True),
            ("ablation_5", ["no_bilinear", "no_mech", "no_family", "no_salt", "no_desc", "no_flags"], 160, False, False),
        ]
        full_model = _build_dummy_full_model(seed=42)
        full_params = sum(p.numel() for p in full_model.parameters() if p.requires_grad)
        prev_params = full_params

        for name, parts, mix_in, expect_desc, expect_flags in expected:
            self.assertIn(name, V.PLAN)
            self.assertEqual(V.parse_ablation(name), parts)
            self.assertEqual(V.build_settings(name), {"prior_lookup": "no_family"})
            self.assertTrue(V.weight_paired(name))
            self.assertEqual(
                new_run_seeds.build_queue([name], [42, 43, 44, 45, 46]),
                [(name, s) for s in [42, 43, 44, 45, 46]],
            )

            m = new_ensemble._build_ablation_skeleton(name, _DummySeqEncoder())
            m_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            self.assertLess(m_params, prev_params)
            prev_params = m_params

            self.assertEqual(m.head.mlp[0].in_features, 389)
            self.assertFalse(m.head.use_bilinear)
            self.assertFalse(m.head.use_gate)
            self.assertEqual(m.head.mech_cols, [])
            for tower in (m.api_tower, m.exc_tower):
                self.assertEqual(tower.mix[0].in_features, mix_in)
                self.assertFalse(tower.use_salt_context)
                self.assertEqual(tower.use_desc, expect_desc)
                self.assertEqual(hasattr(tower, "desc_block"), expect_desc)
                self.assertEqual(hasattr(tower, "flag_block"), expect_flags)
                self.assertEqual(len(tower.flag_cols), 18 if expect_flags else 0)

            m.train()
            logits = m(_dummy_batch(batch_size=3))
            self.assertEqual(logits.shape, (3,))
            self.assertTrue(torch.isfinite(logits).all())
            logits.sum().backward()


if __name__ == "__main__":
    unittest.main()

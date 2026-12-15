"""3-level excipient prior lookup for `new_ablations` (`no_family` ablation).

Removes the hydrate/solvent family match (level 2 of the 4-level cascade), leaving:
    1. Exact canonical stereo-blind SMILES
    2. Morgan-512 nearest neighbour (Tanimoto >= 0.6)
    3. Global fallback (train positive rate)

Also provides row-aligned leave-cluster-out prior computation matching the
row order of `train_df` (matching `src/pgb_prior.py`).
"""

import numpy as np
import pandas as pd
from rdkit import DataStructs

from src.pgb_prior import (ExcipientPriorTable, _canonical_stereo_blind, _morgan512,
                           build_leave_cluster_out_prior_vectors)


class NoFamilyPriorTable(ExcipientPriorTable):
    """3-level ExcipientPriorTable: exact -> Morgan-512 Tanimoto >= 0.6 -> global."""

    def _result(self, p: float, p_family: float, log_n: float, unseen: float) -> dict:
        return {
            "p_exact": p,
            "p_delta": p - self.global_rate,
            "p_family": p_family,
            "log_n": log_n,
            "unseen": unseen,
        }

    def lookup(self, exc_smiles: str) -> dict:
        if not self._fitted:
            raise RuntimeError("Call fit() before lookup().")
        g = self.global_rate

        if pd.isna(exc_smiles) or not exc_smiles:
            return self._result(g, g, 0.0, 1.0)

        # Level 1: Exact canonical stereo-blind SMILES
        key = _canonical_stereo_blind(exc_smiles)
        if key is None:
            key = exc_smiles
        if key in self._exact:
            p, n = self._exact[key]
            return self._result(p, p, float(np.log1p(n)), 0.0)

        # Level 2 (family match skipped): Morgan-512 nearest neighbour (Tanimoto >= 0.6)
        fp_query = _morgan512(exc_smiles)
        if fp_query is not None and self._fps:
            best_sim = 0.0
            best_p = g
            for stored_key, stored_fp in self._fps.items():
                sim = DataStructs.TanimotoSimilarity(fp_query, stored_fp)
                if sim > best_sim:
                    best_sim = sim
                    best_p, _ = self._exact[stored_key]
            if best_sim >= 0.6:
                return self._result(best_p, best_p, 0.0, 0.0)

        # Level 3: Global fallback
        return self._result(g, g, 0.0, 1.0)


def table_class(lookup: str):
    if lookup in (None, "full"):
        return ExcipientPriorTable
    if lookup == "no_family":
        return NoFamilyPriorTable
    raise ValueError(f"unknown prior lookup {lookup!r}")


def leave_cluster_out_priors(train_df: pd.DataFrame, global_rate: float, lookup: str = "full",
                             cluster_col: str = "cluster_id"):
    """Build leave-cluster-out 5-D prior vectors aligned 1-to-1 with `train_df` rows."""
    if lookup in (None, "full"):
        return build_leave_cluster_out_prior_vectors(train_df, cluster_col=cluster_col,
                                                     global_rate=global_rate)
    cls = table_class(lookup)
    df = train_df.copy()
    df["exc_key"] = df["Excipient_Smiles"].astype(str).map(
        lambda x: _canonical_stereo_blind(x) if _canonical_stereo_blind(x) is not None else x
    )
    df["fam_key"] = df["exc_key"]  # unused by NoFamilyPriorTable.lookup

    fps_cache = {}
    for key in df["exc_key"].unique():
        orig = df[df["exc_key"] == key]["Excipient_Smiles"].iloc[0]
        fps_cache[key] = _morgan512(orig)

    unique_clusters = df[cluster_col].unique() if cluster_col in df.columns else [None]
    tables = {}
    for c in unique_clusters:
        pt = cls(global_rate=global_rate)
        pt.fit(df, leave_out_cluster_id=c, _precomputed_fps=fps_cache)
        tables[c] = pt

    priors = []
    for _, row in train_df.iterrows():
        c = row.get(cluster_col)
        exc_smi = row.get("Excipient_Smiles")
        if pd.isna(exc_smi):
            exc_smi = ""
        res = tables[c].lookup(exc_smi)
        priors.append(np.array([
            res["p_exact"], res["p_delta"], res["p_family"], res["log_n"], res["unseen"]
        ], dtype=np.float32))
    return priors

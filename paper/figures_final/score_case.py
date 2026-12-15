"""Score the 14 Wyttenbach pairs with the 5 full_seed* D-MPNN x MACCS checkpoints (ARES ensemble).
Also re-scores the 22 held-out pairs and compares with the saved sealed predictions as a check."""
import os, sys, json
import numpy as np, pandas as pd, torch

PROJ = r"C:/Users/pardhu/Desktop/versions_of_api-exc/project"
sys.path.insert(0, PROJ)
os.chdir(PROJ)
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")
from experiments.ablations_dmpnn_maccs import run_ablation as R
from experiments.ablations_dmpnn_maccs import variants as V
from experiments.ablations_dmpnn_maccs.prior_lookup import table_class
from experiments.encoder_comparison.data import SplitPaths, build_cell_representations
from experiments.encoder_comparison.run_grid import build_encoder, build_model, make_config
from src.dataset import PGBNormStats
from src.utils import seed_everything

OUT = sys.argv[1]
case = pd.read_csv(os.path.join(PROJ, "final_project/data/benchmark/validation_pairs_formulationDE.csv"))
case = case.rename(columns={"drug_name": "Api_name", "excipient_name": "Excipient_name",
                            "drug_cid": "API_CID", "excipient_cid": "Excipient_CID",
                            "drug_smiles": "API_Smiles", "excipient_smiles": "Excipient_Smiles"})
case_in = case[["Api_name", "Excipient_name", "API_CID", "Excipient_CID", "API_Smiles",
                "Excipient_Smiles", "ground_truth"]].copy()
case_in["Outcome1"] = case_in["ground_truth"]

device = torch.device("cpu")
paths = SplitPaths(None, "api_cluster")
ho_df = paths.frame("heldout")
train_df = pd.read_csv(paths.train)
settings = V.build_settings("full")
cell = R.cell_for(settings)
res_case, res_ho, thr = {}, {}, {}
for seed in R.SEEDS:
    name = f"full_seed{seed}"
    seed_everything(seed)
    config = make_config(cell, paths, seed, "cpu", 40)
    R.configure(config, settings)
    config.ablation = "full"
    primary_rep, secondary_rep = build_cell_representations(cell, paths, R.LOOKUP_DIR)
    encoder = build_encoder(config, cell, device)
    train_smiles = list(set(train_df["API_Smiles"].dropna()) | set(train_df["Excipient_Smiles"].dropna()))
    pgb_norm = PGBNormStats.from_smiles_list(train_smiles, with_salt=config.pgb_normalize_salt)
    prior_table = table_class(config.ablation_prior_lookup)(global_rate=config.positive_prior)
    prior_table.fit(train_df, leave_out_cluster_id=None)
    model = build_model(config, cell, encoder, primary_rep, secondary_rep)
    model = V.apply_ablation(model, "full")
    sd = torch.load(os.path.join(R.CKPT_ROOT, name, "best_model.pt"), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(name, "missing", len(missing), "unexpected", len(unexpected), missing[:3], unexpected[:3])
    model.to(device).eval()
    p_ho, _ = R.score(model, ho_df, config, prior_table, pgb_norm, primary_rep, secondary_rep, device)
    p_case, _ = R.score(model, case_in, config, prior_table, pgb_norm, primary_rep, secondary_rep, device)
    saved = pd.read_csv(os.path.join(R.SEALED_ROOT, name, "predictions_heldout.csv"))["probability"].values
    print(name, "max |diff| vs saved held-out:", float(np.max(np.abs(np.asarray(p_ho) - saved))))
    res_case[seed] = np.asarray(p_case); res_ho[seed] = np.asarray(p_ho)
    thr[seed] = json.load(open(os.path.join(R.RUNS_ROOT, name, "run_info.json")))["threshold_from_val"]

ens = np.mean([res_case[s] for s in R.SEEDS], axis=0)
out = case[["pair_no", "Api_name", "Excipient_name", "ground_truth", "formulationde_prediction", "note"]].copy()
for s in R.SEEDS:
    out[f"p_seed{s}"] = res_case[s]
    out[f"pred_seed{s}"] = (res_case[s] >= thr[s]).astype(int)
out["p_ens"] = ens
out["pred_ens"] = (ens >= 0.754).astype(int)
out.to_csv(OUT, index=False)
ho_ens = np.mean([res_ho[s] for s in R.SEEDS], axis=0)
print("held-out ensemble correct at 0.754:", int(((ho_ens >= 0.754).astype(int) == ho_df["Outcome1"].values).sum()))
print(out[["Api_name", "Excipient_name", "ground_truth", "formulationde_prediction", "p_ens", "pred_ens"]].to_string())

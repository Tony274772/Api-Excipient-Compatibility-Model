"""Build every ARES paper figure that this repository has the data for.

    python paper/figures/make_all.py

Outputs vector PDF (for submission) and 600 dpi PNG (for review) into
paper/figures/out/. See README.md in this folder for what is still blocked.
"""

import importlib
import sys
import traceback

import style as S

FIGURES = [
    ("fig01_corpus", "Fig 1  Composition of the corpus"),
    ("fig02_architecture", "Fig 2  ARES architecture (schematic)"),
    ("fig03_confounding", "Fig 3  Source confounding"),
    ("fig04_grid", "Fig 4  The representation grid"),
    ("fig05_final_model", "Fig 5  Final-model performance (panel d pending)"),
    ("fig06_ablation", "Fig 6  Ablation forest plot"),
    ("fig07_external", "Fig 7  The external set as an instrument"),
    ("figS1_training", "Fig S1 Per-seed training curves"),
]

BLOCKED = [
    ("Fig 5(d)", "learned prior trust weight w and the prior's contribution to "
                 "the logit"),
    ("Fig S2", "excipient prior distribution, lookup stage reached, and w per seed"),
]


def main():
    ok, failed = [], []
    for mod, title in FIGURES:
        print(f"\n{title}")
        try:
            m = importlib.import_module(mod)
            importlib.reload(m)
            S.save(m.build(), mod)
            ok.append(mod)
        except Exception:
            traceback.print_exc()
            failed.append(mod)

    print("\n" + "=" * 70)
    print(f"built {len(ok)} of {len(FIGURES)} figures -> {S.OUT_DIR}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
    print("\nStill blocked on artefacts that are not in this repository:")
    for name, what in BLOCKED:
        print(f"  {name:9s} {what}")
    print("  -> both read trained weights. Copy the DGX's")
    print("     checkpoints/ablations_dmpnn_maccs/full_seed*/ (best_model.pt and")
    print("     prior_table.json) and they can be drawn.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

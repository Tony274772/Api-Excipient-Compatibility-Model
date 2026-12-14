"""Flat feature layout for the SHAP analysis of `dmpnn__x_maccs`.

The model reads seven kinds of input. Six of them are flat vectors the dataset hands to the
towers and the head; the seventh, the structural vector, is produced inside the model by the
frozen D-MPNN plus the trainable projection and cross-attention, from the SMILES alone.

For SHAP we lay all of them out as one vector per pair, the structural vectors included, so the
graph branch can be attributed alongside everything else:

    dmpnn_api   128   CLS-pooled, cross-attended D-MPNN vector of the drug
    dmpnn_exc   128   the same for the excipient
    maccs_api   167   MACCS keys of the drug
    maccs_exc   167
    desc_api     12   normalised physicochemical descriptors
    desc_exc     12
    salt_api      8   salt context
    salt_exc      8
    flags_api    18   chemistry flags (these reach the tower AND the head's gate)
    flags_exc    18
    prior         5   excipient incompatibility prior
    mech          5   pair-level reaction-mechanism flags
                 ---
                 676

The order here is the single source of truth: `build_layout()` returns it, and the model wrapper,
the feature names and the group table are all derived from the same object.
"""

from collections import OrderedDict

from rdkit.Chem import MACCSkeys

from src.features import PGB_DESCRIPTOR_NAMES, _FLAG_SMARTS

SALT_NAMES = ["num_fragments", "num_metal_atoms", "num_inorganic_fragments", "formal_charge_total",
              "max_abs_formal_charge", "organic_heavy_atoms", "inorganic_heavy_atoms",
              "has_counterion"]

PRIOR_NAMES = ["p_exact", "p_delta", "p_family", "log_n", "unseen"]

MECH_NAMES_V1 = ["maillard", "ester_amide_hydrolysis", "metal_ion_oxidation",
                 "acid_base_salt_displacement", "schiff_base"]

FLAG_NAMES = [name for name, _ in _FLAG_SMARTS]


def maccs_names():
    """167 MACCS key names, each carrying its SMARTS where RDKit defines one.

    RDKit's `smartsPatts` is 1-indexed and key 0 is a never-set placeholder, which is why
    `src.features.maccs_bits` keeps 167 bits rather than 166.
    """
    patts = MACCSkeys.smartsPatts
    out = []
    for i in range(167):
        smarts = patts.get(i, ("", 0))[0] if isinstance(patts, dict) else ""
        smarts = (smarts or "").strip()
        out.append(f"maccs_{i:03d}" + (f" [{smarts}]" if smarts and smarts != "?" else ""))
    return out


def build_layout(struct_dim=128, maccs_dim=167, n_mech=5):
    """OrderedDict group -> list of feature names, in the order the flat vector uses."""
    desc = list(PGB_DESCRIPTOR_NAMES)
    maccs = maccs_names() if maccs_dim == 167 else [f"maccs_{i:03d}" for i in range(maccs_dim)]
    mech = MECH_NAMES_V1 if n_mech == 5 else [f"mech_{i:02d}" for i in range(n_mech)]
    g = OrderedDict()
    g["dmpnn_api"] = [f"dmpnn_api_{i:03d}" for i in range(struct_dim)]
    g["dmpnn_exc"] = [f"dmpnn_exc_{i:03d}" for i in range(struct_dim)]
    g["maccs_api"] = [f"api::{n}" for n in maccs]
    g["maccs_exc"] = [f"exc::{n}" for n in maccs]
    g["desc_api"] = [f"api::{n}" for n in desc]
    g["desc_exc"] = [f"exc::{n}" for n in desc]
    g["salt_api"] = [f"api::{n}" for n in SALT_NAMES]
    g["salt_exc"] = [f"exc::{n}" for n in SALT_NAMES]
    g["flags_api"] = [f"api::{n}" for n in FLAG_NAMES]
    g["flags_exc"] = [f"exc::{n}" for n in FLAG_NAMES]
    g["prior"] = list(PRIOR_NAMES)
    g["mech"] = list(mech)
    return g


def slices(layout):
    """group -> (start, stop) column indices in the flat vector."""
    out, i = OrderedDict(), 0
    for name, names in layout.items():
        out[name] = (i, i + len(names))
        i += len(names)
    return out


def flat_names(layout):
    names = []
    for v in layout.values():
        names.extend(v)
    return names


def total_dim(layout):
    return sum(len(v) for v in layout.values())

"""Registry of new planned ablations for `dmpnn__x_maccs`.

Inherits all atomic weight-cutting operations and build settings from
`experiments.ablations_dmpnn_maccs.variants` without mutating its `PLAN`, so the
original 25-variant ablation suite and its unit tests stay untouched.

To add another planned ablation (e.g. `ablation_2`):
1. If it combines existing atomic parts, add an entry to `NEW_DESIGNS` and `DESCRIPTIONS`,
   then append its name to `PLAN`.
2. If it introduces a new cut/build rule, define the function (and `BUILD_SETTINGS` /
   `NOT_WEIGHT_PAIRED` entry if needed) and register it in `ABLATIONS`.
"""

from experiments.ablations_dmpnn_maccs import variants as base_variants

# Copy base registries so we can extend them safely without mutating base_variants.
ABLATIONS = dict(base_variants.ABLATIONS)
DESCRIPTIONS = dict(base_variants.DESCRIPTIONS)
BUILD_SETTINGS = dict(base_variants.BUILD_SETTINGS)
NOT_WEIGHT_PAIRED = set(base_variants.NOT_WEIGHT_PAIRED)
REFERENCE = dict(base_variants.REFERENCE)

# Planned new composite/named ablations.
NEW_DESIGNS = {
    # 1. Remove bilinear term (U, V and its gate) + 5 SMARTS mechanism flags from PGBHead.
    "ablation_1": ["no_bilinear", "no_mech"],
    # 2. ablation_1 + 3-level prior lookup (family match removed).
    "ablation_2": ["no_bilinear", "no_mech", "no_family"],
    # 3. ablation_2 + remove 8-value salt context from both towers.
    "ablation_3": ["no_bilinear", "no_mech", "no_family", "no_salt"],
    # 4. ablation_3 + remove 12 RDKit descriptors from both towers.
    "ablation_4": ["no_bilinear", "no_mech", "no_family", "no_salt", "no_desc"],
    # 5. ablation_4 + remove all 18 chemistry flags from both towers.
    "ablation_5": ["no_bilinear", "no_mech", "no_family", "no_salt", "no_desc", "no_flags"],
}

DESCRIPTIONS.update({
    "ablation_1": "ablation_1: no_bilinear (removes U, V, gate) + no_mech (removes 5 SMARTS mechanism flags)",
    "no_family": "no_family: 3-level prior lookup (exact -> Morgan-512 Tanimoto >= 0.6 -> global; family match removed)",
    "ablation_2": "ablation_2: no_bilinear + no_mech + no_family (3-level prior lookup)",
    "ablation_3": "ablation_3: ablation_2 + no_salt (8-value salt context removed)",
    "ablation_4": "ablation_4: ablation_3 + no_desc (12 RDKit descriptors removed)",
    "ablation_5": "ablation_5: ablation_4 + no_flags (all 18 chemistry flags removed)",
})

# Default execution plan for `new_ablations`.
PLAN = [
    "ablation_1",
    "no_family",
    "ablation_2",
    "ablation_3",
    "ablation_4",
    "ablation_5",
]


def parse_ablation(name: str) -> list[str]:
    """Expand a new or combined ablation name (e.g. 'ablation_1' or 'ablation_1+no_salt')
    into atomic ablation names from `ABLATIONS`."""
    raw_parts = name.split("+")
    parts = []
    for part in raw_parts:
        if part in NEW_DESIGNS:
            parts.extend(NEW_DESIGNS[part])
        elif part in base_variants.DESIGNS:
            parts.extend(base_variants.DESIGNS[part])
        else:
            parts.append(part)

    unknown = [p for p in parts if p not in ABLATIONS]
    if unknown:
        available = sorted(set(ABLATIONS) | set(NEW_DESIGNS) | set(base_variants.DESIGNS))
        raise ValueError(f"unknown ablation(s) {unknown}; available: {available}")
    if len(parts) > 1 and "full" in parts:
        raise ValueError("'full' cannot be combined with other ablations")
    return parts


def build_settings(name: str) -> dict:
    """Return merged pre-build settings required by `name`."""
    settings = {}
    for part in parse_ablation(name):
        settings.update(BUILD_SETTINGS.get(part, {}))
    return settings


def describe(name: str) -> str:
    """Human-readable description of `name`."""
    if name in DESCRIPTIONS:
        return DESCRIPTIONS[name]
    return " + ".join(DESCRIPTIONS[p] for p in parse_ablation(name))


def weight_paired(name: str) -> bool:
    """True when every retained layer starts from the exact same weights as `full`."""
    return not any(p in NOT_WEIGHT_PAIRED for p in parse_ablation(name))


def apply_ablation(model, name: str):
    """Apply every atomic ablation in `name` to an already-built `full` model, in order."""
    for part in parse_ablation(name):
        model = ABLATIONS[part](model)
    return model

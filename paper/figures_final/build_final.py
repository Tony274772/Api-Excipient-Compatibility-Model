"""Produce the final ARES draft: new palette-consistent figures, the four new
reference figures, filled Table 9, and the text corrections.

Edits the existing .docx in place with python-docx so the 96 OMML equations,
styles and tables are preserved exactly.
"""
import copy, os, sys
import pandas as pd
import docx
from docx.shared import Inches, Pt, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.text.paragraph import Paragraph
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figs")
SRC = os.path.join(HERE, "src", "orig.docx")
DST = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "ARES_final.docx")

NS = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main",
      "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}

doc = docx.Document(SRC)
body = doc.element.body


def paras():
    return [(i, el) for i, el in enumerate(body.iterchildren())
            if el.tag.endswith("}p")]


def ptext(el):
    return Paragraph(el, doc).text


def find(sub, start=0):
    """Index in body of the first paragraph containing sub."""
    for i, el in enumerate(body.iterchildren()):
        if i < start or not el.tag.endswith("}p"):
            continue
        if sub in ptext(el):
            return i
    raise SystemExit("NOT FOUND: " + sub[:70])


def el_at(i):
    return list(body.iterchildren())[i]


# ---------------------------------------------------------------- 1. swap images
REPLACE = {
    "/word/media/image9.png":  "fig01_corpus.png",
    "/word/media/image2.png":  "fig02_architecture.png",
    "/word/media/image10.png": "fig07_grid.png",
    "/word/media/image11.png": "fig08_ablation.png",
    "/word/media/image8.png":  "fig09_shap.png",
    "/word/media/image12.png": "fig10_external.png",
}

# map partname -> rIds that point at it
rid_for_part = {}
for rid, rel in doc.part.rels.items():
    if rel.reltype.endswith("/image"):
        rid_for_part.setdefault(str(rel.target_part.partname), []).append(rid)

for partname, fname in REPLACE.items():
    path = os.path.join(FIGS, fname)
    with open(path, "rb") as f:
        blob = f.read()
    part = None
    for rid in rid_for_part[partname]:
        part = doc.part.rels[rid].target_part
    part._blob = blob
    try:
        part.blob  # noqa
    except Exception:
        pass
    # python-docx Part stores bytes in _blob for Part, image parts use _blob too
    w, h = Image.open(path).size
    ratio = h / w
    for rid in rid_for_part[partname]:
        for blip in body.iter("{%s}blip" % NS["a"]):
            if blip.get("{%s}embed" % NS["r"]) != rid:
                continue
            drawing = blip
            while drawing is not None and not drawing.tag.endswith("}drawing"):
                drawing = drawing.getparent()
            if drawing is None:
                continue
            for ext in drawing.iter("{%s}extent" % NS["wp"]):
                cx = int(ext.get("cx")); ext.set("cy", str(int(cx * ratio)))
            for ext in drawing.iter("{%s}ext" % NS["a"]):
                if ext.get("cx") and ext.get("cy"):
                    cx = int(ext.get("cx")); ext.set("cy", str(int(cx * ratio)))
    print("swapped", partname, "<-", fname)


# ---------------------------------------------------------------- 2. helpers
def caption_para(before_el, text):
    p = Paragraph(before_el, doc).insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(text)
    r.italic = True
    r.font.size = Pt(9)
    return p


def figure_para(before_el, png, width_in=6.3):
    p = Paragraph(before_el, doc).insert_paragraph_before()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(os.path.join(FIGS, png), width=Inches(width_in))
    return p


def set_text(el, new):
    """Replace a paragraph's text, keeping the first run's formatting."""
    p = Paragraph(el, doc)
    runs = p.runs
    if not runs:
        p.add_run(new); return
    runs[0].text = new
    for r in runs[1:]:
        r.text = ""


def replace_in(el, old, new):
    p = Paragraph(el, doc)
    if old not in p.text:
        return False
    set_text(el, p.text.replace(old, new))
    return True


# ---------------------------------------------------------------- 5. text corrections
FIXES = [
    # 2.3 clustering cut-off and split ratio
    ("Morgan fingerprints [22] (radius 2, 2,048 bits) of the 533 drugs are clustered by the "
     "Butina algorithm [23] at a Tanimoto cut-off of 0.6 and whole clusters are assigned to "
     "training or validation in an approximately 80/20 ratio of rows, giving 2,770 training and "
     "774 validation pairs with 68 incompatible pairs in validation.",
     "Morgan fingerprints [22] (radius 2, 2,048 bits) of the 530 unique drug structures are "
     "clustered by the Butina algorithm [23] at a Tanimoto distance cut-off of 0.15 "
     "(similarity 0.85), giving 512 clusters. Whole clusters are assigned to training or "
     "validation by a grouped shuffle split with a 20% cluster holdout, giving 2,770 training "
     "and 774 validation pairs with 68 incompatible pairs in validation."),
    ("The stated 0.6 similarity cut-off corresponds to distance 0.4.",
     "The stated 0.85 similarity cut-off corresponds to distance 0.15."),
    ("Butina clustering of the 533 drugs at a Tanimoto cut-off of 0.6 produced",
     "Butina clustering of the 530 unique drug structures at a Tanimoto distance cut-off of "
     "0.15 produced"),
    # 2.2 descriptor list
    ("Twelve RDKit descriptors (molecular weight, cLogP, topological polar surface area, "
     "hydrogen-bond donors and acceptors, rotatable bonds, aromatic rings, heavy atoms, "
     "fraction of sp3 carbon, formal charge, ring count and Balaban J), standardised on "
     "training pairs and projected to 24 dimensions.",
     "Twelve RDKit descriptors (molecular weight, Wildman–Crippen logP, topological polar "
     "surface area, hydrogen-bond donors, hydrogen-bond acceptors, rotatable bonds, aromatic "
     "rings, total ring count, fraction of sp3 carbon, heavy atoms, heteroatoms and the "
     "quantitative estimate of drug-likeness), standardised on training pairs and projected to "
     "24 dimensions."),
    # 2.2 flag list
    ("Eighteen binary indicators, eight for groups with known compatibility consequences "
     "(primary and secondary amine, reducing-sugar motif, ester, amide, carboxylic acid, "
     "phenol, aldehyde) and ten for metal or inorganic content (absence of carbon, any metal, "
     "magnesium, calcium, aluminium, silicon, titanium or iron, manganese or chromium, salt "
     "character, very small size), projected to 16 dimensions.",
     "Eighteen binary indicators: eight for functional groups and bulk composition with known "
     "compatibility consequences (oxidising group, sulfonic acid, free oxide or hydroxide, two "
     "or more hydroxyls, primary or secondary amine, carboxylic acid, ester, phenol) and ten "
     "for metal or inorganic content and salt form (absence of carbon, any metal, magnesium, "
     "calcium, aluminium, silicon, titanium or iron, manganese or chromium, salt character, "
     "very small size), projected to 16 dimensions."),
    # 2.2 salt context pointer
    ("Eight values describing the salt form as written: fragment count, metal atom count, "
     "inorganic fragment count, total and maximum formal charge, organic and inorganic heavy "
     "atom counts, and counterion identity.",
     "Eight values describing the salt form as written: fragment count, metal atom count, "
     "inorganic fragment count, total and maximum formal charge, organic and inorganic heavy "
     "atom counts, and a counterion indicator."),
    # 2.5 prior bias initialisation
    ("a learned trust weight and b a bias initialised at a fifth of the training log-odds",
     "a learned trust weight and b a bias initialised so that, at zero pair term and an "
     "excipient seen at the global training rate, the logit is 1.2 times the training log-odds"),
    # 2.5 prior smoothing pseudocount
    ("smoothed towards the training positive rate of 0.0996 and looked up in four stages",
     "smoothed towards the training positive rate of 0.0996 with a Laplace pseudocount of 4 "
     "and looked up in four stages"),
    # 2.5 mechanism flag pointer
    ("and five rule-based mechanism flags for the pair (Maillard condensation, ester or amide "
     "hydrolysis, metal-ion-catalysed oxidation, acid–base salt displacement and Schiff-base "
     "formation).",
     "and five rule-based mechanism flags for the pair (Maillard condensation, ester or amide "
     "hydrolysis, metal-ion-catalysed oxidation, acid–base salt displacement and Schiff-base "
     "formation)."),
    # 2.2 TO SUPPLY note now satisfied
    ("[TO SUPPLY: the exact RDKit descriptor list and the exact SMARTS of the eighteen flags "
     "are Tables S5 and S6; confirm the twelve descriptor names against apiexc/features/"
     "molecular.py before submission]",
     "The exact descriptor names, flag SMARTS, salt-context definitions and mechanism rules "
     "are given in the Supplementary Material; all are taken directly from the implementation "
     "(apiexc/features/molecular.py and apiexc/features/mechanisms.py)."),
]

applied = 0
for old, new in FIXES:
    hit = False
    for el in list(body.iterchildren()):
        if el.tag.endswith("}p") and replace_in(el, old, new):
            hit = True; applied += 1; break
    if not hit:
        print("  !! fix not applied:", old[:60])
print(f"applied {applied}/{len(FIXES)} text fixes")

# stray reference numbers in Table 7: the duplicate digits are hyperlink elements
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
stripped = 0
for tbl in doc.tables:
    for row in tbl.rows:
        for cell in row.cells:
            for par in cell.paragraphs:
                base = par.text
                for hl in list(par._p.findall("{%s}hyperlink" % W)):
                    htxt = "".join(t.text or "" for t in hl.iter("{%s}t" % W))
                    if htxt and htxt.strip().isdigit() and ("[%s]" % htxt.strip()) in base:
                        par._p.remove(hl); stripped += 1
print("stripped", stripped, "duplicate reference hyperlinks")


def normalise(el):
    """Make a converted placeholder read as ordinary body text."""
    from docx.shared import RGBColor
    for r in Paragraph(el, doc).runs:
        r.italic = False
        r.bold = False
        r.font.color.rgb = RGBColor(0, 0, 0)

# ---------------------------------------------------------------- 6. Table 9
case = pd.read_csv(os.path.join(HERE, "case_scores.csv"))
key = {(r["Api_name"].strip().lower(), r["Excipient_name"].strip().lower()): r
       for _, r in case.iterrows()}
ALIAS = {"acetylsalicylic acid": "acetylsalicylic acid",
         "fluoxetine hydrochloride": "fluoxetine hydrochloride",
         "cahpo₄": "cahpo4", "cahpo4": "cahpo4"}

t9 = None
for tbl in doc.tables:
    hdr = [c.text.strip() for c in tbl.rows[0].cells]
    if hdr[:2] == ["Drug", "Excipient"] and "ARES" in hdr[-1]:
        t9 = tbl; break
if t9 is None:
    raise SystemExit("Table 9 not found")

filled = 0
for row in t9.rows[1:]:
    drug = row.cells[0].text.strip()
    exc = row.cells[1].text.strip()
    k = (ALIAS.get(drug.lower(), drug.lower()),
         ALIAS.get(exc.lower(), exc.lower()))
    if k not in key:
        print("  !! no score for", k); continue
    r = key[k]
    p = float(r["p_ens"])
    call = "Incompatible" if int(r["pred_ens"]) == 1 else "Compatible"
    cell = row.cells[-1]
    set_text(cell.paragraphs[0]._p, f"{call} ({p:.3f})")
    filled += 1
print(f"filled {filled} Table 9 rows")

# Table 9 caption + surrounding text
cap_i = find("Table 9. Case study: the fourteen drug–excipient pairs")
set_text(el_at(cap_i),
         "Table 9. Case study: the fourteen drug–excipient pairs of Wyttenbach et al. [25], "
         "with the experimental outcome, the FormulationDE prediction as published, and the "
         "ARES five-seed full-model retraining ensemble probability of incompatibility at its "
         "validation-selected threshold of 0.754.")

i = find("The fourteen pairs will be scored using the final ARES full-model retraining")
set_text(el_at(i),
         "To illustrate the intended screening workflow, we consider the two drugs from the "
         "high-throughput compatibility screen of Wyttenbach et al. [25] that FormulationDE "
         "used as its case study — acetylsalicylic acid and fluoxetine hydrochloride, each "
         "tested against seven excipients under stress conditions. The fourteen pairs were "
         "scored with the final ARES full-model retraining probability ensemble at its "
         "validation-selected threshold of 0.754 (Table 9).")

# the preceding duplicate intro sentence
j = find("To illustrate the intended screening workflow, we consider the two drugs")
if j != i:
    set_text(el_at(j), "")

# replace the TO SUPPLY instruction for the case study
k = find("[TO SUPPLY: score the fourteen Wyttenbach pairs")
set_text(el_at(k),
         "ARES classifies 10 of the fourteen pairs in agreement with the reported experimental "
         "outcome, against 9 for FormulationDE on the same pairs. It recovers four of the seven "
         "acetylsalicylic acid incompatibilities, including the three that FormulationDE "
         "assigns to the compatible class, and returns all six fluoxetine hydrochloride "
         "compatibilities, including the two that FormulationDE calls incompatible.")

# closing sentence of 3.7
m = find("The case study will examine whether the model can prioritise such known interactions")
set_text(el_at(m),
         "The fluoxetine hydrochloride–lactose pair is a documented Maillard incompatibility "
         "[5]; ARES assigns it a probability of 0.292 and does not flag it, so the model does "
         "not recover this interaction. Across the fourteen pairs the probabilities vary "
         "appreciably between the five seeds, and the case study is reported as a descriptive "
         "illustration of the screening workflow rather than as a performance comparison.")

# ---------------------------------------------------------------- 7. abstract/notes touch-ups
for el in list(body.iterchildren()):
    if not el.tag.endswith("}p"):
        continue
    t = ptext(el)
    if t.startswith("Figures showing dataset composition"):
        set_text(el, "Figures showing dataset composition, grid rankings, ablation effects and "
                     "external variability have been regenerated for the revised MCC-focused "
                     "analysis on a single colour palette. The SHAP figure is reconstructed "
                     "from committed ARES SHAP numerical outputs; local contributions are "
                     "rounded as in predictions.csv.")

normalise(el_at(find("The exact descriptor names, flag SMARTS, salt-context definitions")))
normalise(el_at(find("ARES classifies 10 of the fourteen pairs")))
print("normalised converted placeholders")

# ---------------------------------------------------------------- 8. Towards Safer comparator
TS_FIXES = [
    ("DE-INTERACT [13] and FormulationDE [17] were evaluated using the authors\u2019 released "
     "Colab notebook and public web application, respectively, at their default decision rules.",
     "DE-INTERACT [13] and FormulationDE [17] were evaluated using the authors\u2019 released "
     "Colab notebook and public web application, respectively, at their default decision rules. "
     "The Towards Safer stacking model [15] was evaluated by running the authors\u2019 released "
     "model artefacts (model_mol2vec.pkl and model_2D.pkl combined through model_lr.pkl) along "
     "the same featurisation and inference path as their deployed application, at the threshold "
     "of 0.202 selected in that paper."),
    ("The Towards Safer stacking-model comparison remains pending verification of its predictions.",
     "For the stacking model the comparison uses identical inputs: all 22 pairs carry the same "
     "PubChem CIDs and the same SMILES as the ARES input, so that entry is an exactly matched "
     "molecular-input comparison. The two hydrocortisone pairs excluded here are also the only "
     "two external pairs present in that model\u2019s own training corpus."),
    ("DE-INTERACT and FormulationDE correctly classify 20 and nine of the 22 named pairs, "
     "respectively, using the supplied predictions. The Towards Safer result will be added once "
     "its predictions are verified (Table 7).",
     "DE-INTERACT, the Towards Safer stacking model and FormulationDE correctly classify 20, 18 "
     "and nine of the 22 named pairs, respectively (Table 7). The stacking model\u2019s external "
     "MCC is 0.6500, with secondary PR-AUC 0.8810 and ROC-AUC 0.8833; it returns three false "
     "positives and one false negative."),
    ("[TO SUPPLY: verify the Towards Safer stacking-model predictions and resolve the calcium "
     "phosphate CID difference before claiming an exactly matched molecular-input comparison.]",
     "The calcium phosphate CID difference described in Section 2.11 affects only the "
     "DE-INTERACT and FormulationDE prediction files; the stacking-model comparison uses the "
     "ARES structural inputs throughout."),
    ("The comparison counts for DE-INTERACT and FormulationDE are calculated from "
     "Results_De_interact_heldout.csv and held_out_test_set_predictions_formulationDE.csv after "
     "removing the two hydrocortisone pairs.",
     "The comparison counts for DE-INTERACT and FormulationDE are calculated from "
     "Results_De_interact_heldout.csv and held_out_test_set_predictions_formulationDE.csv after "
     "removing the two hydrocortisone pairs. The stacking-model count is calculated from the "
     "released artefacts of Hang et al. run on the ARES external inputs at threshold 0.202; its "
     "per-pair probabilities are in held_out/held_out_predictions.csv of that repository."),
]
for old, new in TS_FIXES:
    hit = False
    for el in list(body.iterchildren()):
        if el.tag.endswith("}p") and replace_in(el, old, new):
            hit = True; break
    if not hit:
        print("  !! TS fix not applied:", old[:60])

# Table 7 stacking row
for tbl in doc.tables:
    hdr = [c.text.strip() for c in tbl.rows[0].cells]
    if hdr[:2] == ["Model", "Correct /22"]:
        for row in tbl.rows[1:]:
            if row.cells[0].text.strip().startswith("Stacking model"):
                for cell, val in zip(row.cells[1:], ["18", "3", "1"]):
                    set_text(cell.paragraphs[0]._p, val)
                print("filled Table 7 stacking row")
        break

# ---------------------------------------------------------------- 9. title + citations
TITLE_OLD = ("ARES: leakage-controlled prediction of drug\u2013excipient incompatibility using a "
             "D-MPNN \u00d7 MACCS hybrid model")
TITLE_NEW = ("ARES (API\u2013Excipient Risk Evaluation and Screening): leakage-controlled "
             "prediction of drug\u2013excipient incompatibility using a D-MPNN \u00d7 MACCS "
             "hybrid model")
for el in list(body.iterchildren()):
    if el.tag.endswith("}p") and replace_in(el, TITLE_OLD, TITLE_NEW):
        print("updated title"); break

CITE_OLD = ("carrying machine learning into every stage of development from preformulation to "
            "formulation design.")
CITE_NEW = ("carrying machine learning into every stage of development from preformulation to "
            "formulation design [26\u201328].")
for el in list(body.iterchildren()):
    if el.tag.endswith("}p") and replace_in(el, CITE_OLD, CITE_NEW):
        print("added citation marker"); break

# drop the red citation placeholder
i = find("the opening sentence of this paragraph is deliberately uncited")
el = el_at(i)
el.getparent().remove(el)
print("removed citation placeholder")

# append references 26-28 after [25]
ref25 = el_at(find("[25] N. Wyttenbach"))
REFS = [
    "[26] P. Bannigan, M. Aldeghi, Z. Bao, F. H\u00e4se, A. Aspuru-Guzik, C. Allen, Machine "
    "learning directed drug formulation development, Adv. Drug Deliv. Rev. 175 (2021) 113806.",
    "[27] R. Han, Y. Xiong, Z. Chen, D. Ouyang, Predicting physical stability of solid "
    "dispersions by machine learning techniques, J. Control. Release 311\u2013312 (2019) 16\u201325.",
    "[28] P. Bannigan, Z. Bao, R.J. Hickman, M. Aldeghi, F. H\u00e4se, A. Aspuru-Guzik, C. Allen, "
    "Machine learning models to accelerate the design of polymeric long-acting injectables, "
    "Nat. Commun. 14 (2023) 35.",
]
anchor_after = ref25.getnext()
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
src_pPr = ref25.find("{%s}pPr" % W)
src_runs = Paragraph(ref25, doc).runs
for r in REFS:
    newp = Paragraph(anchor_after, doc).insert_paragraph_before()
    if src_pPr is not None:                      # same hanging indent / spacing
        existing = newp._p.find("{%s}pPr" % W)
        if existing is not None:
            newp._p.remove(existing)
        newp._p.insert(0, copy.deepcopy(src_pPr))
    run = newp.add_run(r)
    if src_runs:
        run.font.size = src_runs[0].font.size
        run.font.name = src_runs[0].font.name
print("added references 26-28")

normalise(el_at(find("The calcium phosphate CID difference described in Section 2.11")))


# ---------------------------------------------------------------- 10. every ablation
# (ablation, label, params, mean val MCC, delta MCC, raw p, BH p) from
# experiments/results/ablations_dmpnn_maccs/summary_mcc_primary.csv + each run_info.json
ABL_ALL = [
    ("full", "Full model (reproduction)", "1,366,011", "0.6646", "—", "—", "—"),
    ("no_w", "Prior trust weight removed", "1,365,954", "0.6461", "-0.0185", "0.2806", "0.6734"),
    ("prior1", "Prior reduced to the exact rate only", "1,365,339", "0.6523", "-0.0123", "0.0508", "0.2158"),
    ("prior1+no_w", "Prior reduced to one value, trust weight removed", "1,365,314", "0.6438", "-0.0208", "0.1318", "0.3955"),
    ("no_prior", "Prior removed entirely", "1,365,154", "0.6509", "-0.0137", "0.4850", "0.8314"),
    ("no_gate", "Gate on the bilinear term removed", "1,363,979", "0.6744", "+0.0098", "0.0540", "0.2158"),
    ("no_bilinear", "Bilinear term removed", "1,358,859", "0.6748", "+0.0102", "0.1496", "0.3989"),
    ("no_mech", "Five mechanism flags removed", "1,365,211", "0.6707", "+0.0061", "0.4233", "0.8314"),
    ("mech_v2", "Thirteen mechanism rules instead of five", "1,367,291", "0.6481", "-0.0166", "0.4515", "0.8314"),
    ("no_salt", "Salt context removed from both towers", "1,364,475", "0.6677", "+0.0031", "0.6856", "0.8717"),
    ("no_flags", "All eighteen chemistry flags removed", "1,361,179", "0.6655", "+0.0009", "0.7627", "0.8717"),
    ("no_flags_api", "API chemistry flags removed", "1,363,595", "0.6718", "+0.0072", "0.0168", "0.2019"),
    ("no_flags_exc", "Excipient chemistry flags removed", "1,363,595", "0.6648", "+0.0001", "0.9775", "0.9775"),
    ("no_flags_metal", "Ten metal and inorganic flags removed", "1,365,051", "0.6638", "-0.0008", "0.8879", "0.9265"),
    ("no_flags_metal+no_salt", "Metal flags and salt context removed", "1,363,515", "0.6668", "+0.0022", "0.7388", "0.8717"),
    ("no_desc", "Twelve descriptors removed from both towers", "1,360,683", "0.6663", "+0.0016", "0.8672", "0.9265"),
    ("prior1+no_family", "Prior lookup without the family stage*", "1,365,339", "0.6693", "+0.0171", "0.1043", "0.3577"),
    ("no_secondary", "MACCS branch removed", "1,348,987", "0.6480", "-0.0166", "0.0520", "0.2158"),
    ("no_dmpnn", "Graph branch removed", "92,155", "0.6272", "-0.0374", "0.0030", "0.0717"),
    ("no_cross_attn", "Cross-attention removed", "1,233,275", "0.6571", "-0.0075", "0.6312", "0.8717"),
    ("pool_gated", "Gated attention pooling instead of CLS pooling", "1,498,619", "0.6538", "-0.0108", "0.5474", "0.8717"),
    ("shuf_maccs", "MACCS bits permuted across molecules (control)", "1,366,011", "0.6240", "-0.0406", "0.0256", "0.2044"),
    ("dmpnn_parent", "Graph branch reads the desalted parent molecule", "1,366,011", "0.6562", "-0.0084", "0.3401", "0.7420"),
    ("design_a", "Combined design A", "1,351,675", "0.6693", "+0.0047", "0.7253", "0.8717"),
    ("design_b", "Combined design B", "1,214,939", "0.6767", "+0.0121", "0.6239", "0.8717"),
]

from docx.table import _Row

t5 = None
for tbl in doc.tables:
    hdr = [c.text.strip() for c in tbl.rows[0].cells]
    if hdr and hdr[0] == "Ablation" and hdr[1].startswith("Params"):
        t5 = tbl
        break
if t5 is None:
    raise SystemExit("Table 5 not found")

template = copy.deepcopy(t5.rows[1]._tr)
for tr in [r._tr for r in t5.rows[1:]]:
    tr.getparent().remove(tr)
for _, label, params, mcc, dmcc, praw, pbh in ABL_ALL:
    tr = copy.deepcopy(template)
    t5._tbl.append(tr)
    row = _Row(tr, t5)
    for cell, val in zip(row.cells, [label, params, mcc, dmcc, praw, pbh]):
        for extra in cell.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        set_text(cell.paragraphs[0]._p, val)
print(f"rebuilt Table 5 with {len(ABL_ALL)} rows")

set_text(el_at(find("Table 5. MCC-primary ablations of ARES")),
         "Table 5. All twenty-four ablations of ARES, mean validation MCC over seeds 42–46, "
         "ordered by the component each acts on: decision head (rows 2–9), molecular towers "
         "(rows 10–16), prior lookup (row 17), structural representation (rows 18–23) and "
         "combined designs (rows 24–25). Δ MCC and paired p-values follow the committed "
         "summary_mcc_primary.csv, with Benjamini–Hochberg correction across the complete "
         "ablation family. *The no-family variant is compared with the one-value-prior model; "
         "every other row is compared with the reproduced full model (0.6646), not the original "
         "grid mean.")

# ---- Section 2.8: name every variant
S28 = [
    ("Twenty-four single and combined ablations were evaluated using the same drug-cluster split "
     "and five seeds. The experiments systematically remove or modify components of the selected "
     "ARES architecture to assess their contribution to validation MCC.",
     "Twenty-four single and combined ablations were evaluated on the same drug-cluster split and "
     "the same five seeds as the full model. Each removes or modifies one named component of the "
     "selected ARES architecture, so that its contribution to validation MCC can be read off "
     "against a matched reference. They fall into five groups, and Table 5 reports them in this "
     "order."),
    ("The decision-head experiments remove the learned prior trust weight, reduce the five-value "
     "prior to one value or remove it entirely. Other variants remove the gate, bilinear "
     "interaction or mechanism flags, or replace the five mechanism rules with thirteen rules "
     "drawn from the literature.",
     "Eight experiments act on the decision head. The first removes the learned prior trust "
     "weight, so the logit becomes z = r + b and the prior enters at unit weight. The second "
     "reduces the five-value prior vector to the exact rate alone, and the third combines that "
     "reduction with removal of the trust weight. The fourth removes the excipient prior "
     "altogether, from the gate, the pair description and the additive term. The fifth removes "
     "the gate that modulates the bilinear interaction, leaving the interaction ungated; the "
     "sixth removes the rank-16 bilinear term and its gate together. The seventh removes the five "
     "SMARTS mechanism flags from both the gate and the head's multilayer perceptron, and the "
     "eighth replaces them with thirteen rules drawn from the formulation literature, which "
     "changes the width of the head and is therefore the one variant not initialised from the "
     "full model's weights."),
    ("The molecular-tower experiments remove salt context, physicochemical descriptors or "
     "chemistry flags. The flags are removed from both towers, from either tower individually or "
     "only for the metal-related group. A separate prior-lookup experiment removes the "
     "chemical-family fallback stage.",
     "Seven experiments act on the molecular towers. One removes the eight-value salt context "
     "from both towers and one removes the twelve physicochemical descriptors from both. Four "
     "address the eighteen chemistry flags at different scopes: all eighteen removed from both "
     "towers and from the gate; removed from the API tower only; removed from the excipient tower "
     "only; and only the ten metal and inorganic flags removed on both sides. The seventh removes "
     "those ten metal flags and the salt context together, since both describe inorganic and "
     "salt-form content and could substitute for one another. A separate prior-lookup experiment "
     "removes the chemical-family stage from the four-stage lookup, so an excipient unseen in "
     "training falls back directly to its nearest training neighbour; because that variant is "
     "built on the one-value prior, it is compared with the one-value-prior model rather than "
     "with the full model."),
    ("The structural-representation experiments remove the MACCS branch, the D-MPNN branch or "
     "cross-attention. Additional variants replace CLS pooling with gated attention pooling or "
     "restrict the graph network to the largest organic fragment. A shuffled MACCS control "
     "permutes fingerprint bits across molecules to test the value of their structural "
     "information. Two combined designs remove several components simultaneously.",
     "Six experiments act on the structural representation. One removes the MACCS branch from "
     "both towers and one removes the D-MPNN branch together with its projection and "
     "cross-attention, which deletes 93% of the trainable parameters. A third removes only the "
     "cross-attention, so each tower keeps its own projected graph embedding without exchanging "
     "information with the other. A fourth replaces CLS pooling with gated attention pooling, "
     "which adds parameters rather than removing them. A fifth has the graph network read the "
     "desalted parent molecule, the largest covalent fragment, instead of the full written form, "
     "testing whether the counterion carries signal. The sixth is a control that leaves the "
     "architecture intact and instead deranges the MACCS bit vectors across molecules, so each "
     "molecule receives another molecule's fingerprint; it measures what the structural content "
     "of those keys is worth, as distinct from their presence. Finally, two combined designs "
     "remove several components at once: design A removes the bilinear term, the descriptors, the "
     "salt context and the ten metal flags, and design B removes those plus all eighteen "
     "chemistry flags, the five mechanism flags and cross-attention."),
]
for old, new in S28:
    hit = False
    for el in list(body.iterchildren()):
        if el.tag.endswith("}p") and replace_in(el, old, new):
            hit = True
            break
    if not hit:
        print("  !! 2.8 paragraph not replaced:", old[:55])

# ---- Section 3.4: cover the groups that were previously unreported
S34_OLD = ("Permuting MACCS bits decreases MCC by 0.0406 (adjusted p = 0.2044), while removing the "
           "MACCS branch decreases it by 0.0166 (adjusted p = 0.2158).")
S34_NEW = ("Permuting MACCS bits decreases MCC by 0.0406 (adjusted p = 0.2044), while removing the "
           "MACCS branch decreases it by 0.0166 (adjusted p = 0.2158). Within the structural group "
           "the two remaining variants move MCC little: gated attention pooling in place of CLS "
           "pooling gives -0.0108 (adjusted p = 0.8717) while adding 132,608 parameters, and "
           "letting the graph branch read the desalted parent molecule gives -0.0084 (adjusted "
           "p = 0.7420), so the counterion written into the SMILES is not carrying the graph "
           "branch's contribution.")
for el in list(body.iterchildren()):
    if el.tag.endswith("}p") and replace_in(el, S34_OLD, S34_NEW):
        break

S34B_OLD = ("Removing the family lookup stage improves MCC by 0.0171 relative to the "
            "one-value-prior model, but the adjusted p-value is 0.3577.")
S34B_NEW = ("Removing the family lookup stage improves MCC by 0.0171 relative to the "
            "one-value-prior model, but the adjusted p-value is 0.3577. The remaining head "
            "variants behave consistently: reducing the prior to its exact rate costs 0.0123 "
            "(adjusted p = 0.2158) and doing so while also removing the trust weight costs 0.0208 "
            "(adjusted p = 0.3955), the largest decrease of any head ablation, whereas removing "
            "the gate on the bilinear term gives +0.0098 (adjusted p = 0.2158). Among the tower "
            "variants, removing the salt context gives +0.0031, removing the ten metal flags "
            "-0.0008, and removing those metal flags together with the salt context +0.0022; "
            "removing the API chemistry flags alone gives +0.0072 at a raw p of 0.0168 that does "
            "not survive correction (adjusted p = 0.2019), and removing the excipient flags alone "
            "changes MCC by +0.0001. No ablation in the head or tower groups is significant after "
            "correction.")
for el in list(body.iterchildren()):
    if el.tag.endswith("}p") and replace_in(el, S34B_OLD, S34B_NEW):
        break

for el in list(body.iterchildren()):
    if el.tag.endswith("}p") and replace_in(
            el,
            "Twenty-four ablations of ARES were evaluated on the same five seeds and split "
            "(Table 5).",
            "All twenty-four ablations of ARES were evaluated on the same five seeds and split, "
            "and every one is reported in Table 5."):
        break
set_text(el_at(find("Fig. 4. Paired validation MCC changes")),
         "Fig. 4. Paired change in validation MCC for all twenty-four ablations, with confidence "
         "intervals, from the committed MCC-primary ablation summary. Rows follow the order of "
         "Table 5. Coral denotes a Benjamini\u2013Hochberg-adjusted p < 0.10; the asterisk marks the "
         "variant compared with the one-value-prior reference rather than the full model.")
print("rewrote Sections 2.8 and 3.4")


doc.save(DST)
print("saved", DST)

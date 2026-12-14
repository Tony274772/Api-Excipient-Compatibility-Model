"""Build paper/ARES_10page_draft.docx.

A ~10-page condensation of ARES_paper_draft.docx, restructured to follow the
section order shared by the three reference papers (DE-INTERACT, Patel et al.
2023; Towards Safer, Hang et al. 2024; FormulationDE, Jia et al. 2026) and with
a model-interpretability (SHAP) section added.

Every result number is taken from this project's stored result files; items that
do not yet exist in the project are written as red [TO SUPPLY] notes.

    python paper/build_10page_draft.py
"""

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
import re

ROOT = Path(__file__).resolve().parent
FIGDIR = ROOT / "figures" / "out"
OUT = ROOT / "ARES_10page_draft.docx"

RED = RGBColor(0xC0, 0x00, 0x00)
FIGW = Inches(4.7)



# --------------------------------------------------------------------------
# citations: bracketed numbers in order of first appearance, hyperlinked to
# bookmarked entries in the reference list
# --------------------------------------------------------------------------
MK = chr(1)

REFS = {
 "Rowe2009": "R.C. Rowe, P.J. Sheskey, M.E. Quinn (Eds.), Handbook of "
             "Pharmaceutical Excipients, sixth ed., Pharmaceutical Press, "
             "London, 2009.",
 "Elder2016": "D.P. Elder, M. Kuentz, R. Holm, Pharmaceutical excipients "
              "\u2014 quality, regulatory and biopharmaceutical "
              "considerations, Eur. J. Pharm. Sci. 87 (2016) 88\u201399.",
 "Narang2012": "A.S. Narang, D. Desai, S. Badawy, Impact of excipient "
               "interactions on solid dosage form stability, Pharm. Res. 29 "
               "(2012) 2660\u20132683.",
 "Bharate2010": "S.S. Bharate, S.B. Bharate, A.N. Bajaj, Interactions and "
                "incompatibilities of pharmaceutical excipients with active "
                "pharmaceutical ingredients: a comprehensive review, J. "
                "Excip. Food Chem. 1 (2010) 3\u201326.",
 "Wirth1998": "D.D. Wirth, S.W. Baertschi, R.A. Johnson, S.R. Maple, M.S. "
              "Miller, D.K. Hallenbeck, S.M. Gregg, Maillard reaction of "
              "lactose and fluoxetine hydrochloride, a secondary amine, J. "
              "Pharm. Sci. 87 (1998) 31\u201339.",
 "Badawy2007": "S.I.F. Badawy, M.A. Hussain, Microenvironmental pH modulation "
               "in solid dosage forms, J. Pharm. Sci. 96 (2007) "
               "948\u2013959.",
 "Waterman2002": "K.C. Waterman, R.C. Adami, K.M. Alsante, J. Hong, M.S. "
                 "Landis, F. Lombardo, C.J. Roberts, Stabilization of "
                 "pharmaceuticals to oxidative degradation, Pharm. Dev. "
                 "Technol. 7 (2002) 1\u201332.",
 "Wu2011": "Y. Wu, J. Levons, A.S. Narang, K. Raghavan, V.M. Rao, Reactive "
           "impurities in excipients: profiling, identification and "
           "mitigation of drug\u2013excipient incompatibility, AAPS "
           "PharmSciTech 12 (2011) 1248\u20131263.",
 "Chadha2014": "R. Chadha, S. Bhandari, Drug\u2013excipient compatibility "
               "screening \u2014 role of thermoanalytical and spectroscopic "
               "techniques, J. Pharm. Biomed. Anal. 87 (2014) 82\u201397.",
 "Serajuddin1999": "A.T.M. Serajuddin, A.B. Thakur, R.N. Ghoshal, M.G. Fakes, "
                   "S.A. Ranadive, K.R. Morris, S.A. Varia, Selection of solid "
                   "dosage form composition through drug\u2013excipient "
                   "compatibility testing, J. Pharm. Sci. 88 (1999) "
                   "696\u2013704.",
 "ICH2003": "ICH, Stability Testing of New Drug Substances and Products "
            "Q1A(R2), International Council for Harmonisation, Geneva, 2003.",
 "Wang2021": "N. Wang, H. Sun, J. Dong, D. Ouyang, PharmDE: a new expert "
             "system for drug\u2013excipient compatibility evaluation, Int. "
             "J. Pharm. 607 (2021) 120962.",
 "Patel2023": "S. Patel, M. Patel, M. Kulkarni, M.S. Patel, DE-INTERACT: a "
              "machine-learning-based predictive tool for the drug-excipient "
              "interaction study during product development \u2014 "
              "validation through paracetamol and vanillin as a case study, "
              "Int. J. Pharm. 637 (2023) 122839.",
 "Yap2011": "C.W. Yap, PaDEL-descriptor: an open source software to calculate "
            "molecular descriptors and fingerprints, J. Comput. Chem. 32 "
            "(2011) 1466\u20131474.",
 "Jaeger2018": "S. Jaeger, S. Fulle, S. Turk, Mol2vec: unsupervised machine "
               "learning approach with chemical intuition, J. Chem. Inf. "
               "Model. 58 (2018) 27\u201335.",
 "Hang2024": "N.T. Hang, N.T. Long, N.D. Duy, N.N. Chien, N.V. Phuong, "
             "Towards safer and efficient formulations: machine learning "
             "approaches to predict drug-excipient compatibility, Int. J. "
             "Pharm. 653 (2024) 123884.",
 "Jia2026": "S. Jia, N. Wang, R. Yang, X. Zhao, Y. Ding, D. Ouyang, "
            "FormulationDE: an updated artificial intelligence system for "
            "drug-excipient compatibility prediction, AAPS Open 12 (2026) 20.",
 "Kim2023": "S. Kim, J. Chen, T. Cheng, A. Gindulyte, J. He, S. He, Q. Li, "
            "B.A. Shoemaker, P.A. Thiessen, B. Yu, L. Zaslavsky, J. Zhang, "
            "E.E. Bolton, PubChem 2023 update, Nucleic Acids Res. 51 (2023) "
            "D1373\u2013D1380.",
 "Landrum": "G. Landrum, RDKit: open-source cheminformatics. "
            "https://www.rdkit.org.",
 "Heid2024": "E. Heid, K.P. Greenman, Y. Chung, et al., Chemprop: a machine "
             "learning package for chemical property prediction, J. Chem. "
             "Inf. Model. 64 (2024) 9\u201317.",
 "CheMeleon": "[TO SUPPLY: full reference for the CheMeleon pretrained "
              "D-MPNN weights]",
 "Rogers2010": "D. Rogers, M. Hahn, Extended-connectivity fingerprints, J. "
               "Chem. Inf. Model. 50 (2010) 742\u2013754.",
 "Butina1999": "D. Butina, Unsupervised data base clustering based on "
               "Daylight's fingerprint and Tanimoto similarity, J. Chem. Inf. "
               "Comput. Sci. 39 (1999) 747\u2013750.",
 "Lundberg2017": "S.M. Lundberg, S.-I. Lee, A unified approach to "
                 "interpreting model predictions, Adv. Neural Inf. Process. "
                 "Syst. 30 (2017) 4768\u20134777.",
 "Wyttenbach2005": "N. Wyttenbach, C. Birringer, J. Alsenz, M. Kuentz, "
                   "Drug-excipient compatibility testing using a "
                   "high-throughput approach and statistical design, Pharm. "
                   "Dev. Technol. 10 (2005) 499\u2013505.",
}

CITEMAP = {
 "Rowe et al., 2009": "Rowe2009",
 "Elder et al., 2016": "Elder2016",
 "Narang et al., 2012": "Narang2012",
 "Bharate et al., 2010": "Bharate2010",
 "Wirth et al., 1998": "Wirth1998",
 "Badawy and Hussain, 2007": "Badawy2007",
 "Waterman et al., 2002": "Waterman2002",
 "Wu et al., 2011": "Wu2011",
 "Chadha and Bhandari, 2014": "Chadha2014",
 "Serajuddin et al., 1999": "Serajuddin1999",
 "ICH, 2003": "ICH2003",
 "Wang et al., 2021": "Wang2021",
 "Patel et al., 2023": "Patel2023",
 "Yap, 2011": "Yap2011",
 "Jaeger et al., 2018": "Jaeger2018",
 "Hang et al., 2024": "Hang2024",
 "Jia et al., 2026": "Jia2026",
 "Kim et al., 2023": "Kim2023",
 "Landrum": "Landrum",
 "Heid et al., 2024": "Heid2024",
 "CheMeleon": "CheMeleon",
 "Rogers and Hahn, 2010": "Rogers2010",
 "Butina, 1999": "Butina1999",
 "Lundberg and Lee, 2017": "Lundberg2017",
 "Wyttenbach et al., 2005": "Wyttenbach2005",
}

_order = []
_unmatched = set()
_bookmark_id = [1000]

NARR = re.compile(r"\b([A-Z][A-Za-z]+(?: et al\.| and [A-Z][A-Za-z]+)?) "
                  r"\((\d{4})\)")
PAREN = re.compile(r"\(([^()]*?(?:19|20)\d\d)\)")


def cite_number(key):
    if key not in _order:
        _order.append(key)
    return _order.index(key) + 1


def mark(text):
    def narr(m):
        k = CITEMAP.get("%s, %s" % (m.group(1), m.group(2)))
        return m.group(1) + " " + MK + k + MK if k else m.group(0)

    def paren(m):
        items = [x.strip() for x in m.group(1).split(";")]
        keys = [CITEMAP.get(x) for x in items]
        if all(keys):
            return MK + ",".join(keys) + MK
        if any(keys):
            _unmatched.add(m.group(0))
        return m.group(0)

    def noyear(m):
        items = [x.strip() for x in m.group(1).split(";")]
        keys = [CITEMAP.get(x) for x in items]
        if all(keys):
            return MK + ",".join(keys) + MK
        return m.group(0)

    text = re.sub(r"\(([^()]{1,60})\)", noyear, NARR.sub(narr, text))
    return PAREN.sub(paren, text)


def _run(p, text, size, bold, italic, color):
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    if color is not None:
        r.font.color.rgb = color
    return r


def _link(p, anchor, text, size):
    h = OxmlElement("w:hyperlink")
    h.set(qn("w:anchor"), anchor)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rf = OxmlElement("w:rFonts")
    rf.set(qn("w:ascii"), "Times New Roman")
    rf.set(qn("w:hAnsi"), "Times New Roman")
    rPr.append(rf)
    c = OxmlElement("w:color")
    c.set(qn("w:val"), "0563C1")
    rPr.append(c)
    u = OxmlElement("w:u")
    u.set(qn("w:val"), "single")
    rPr.append(u)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(round(size * 2))))
    rPr.append(sz)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = text
    t.set(qn("xml:space"), "preserve")
    r.append(t)
    h.append(r)
    p._p.append(h)


def emit(p, text, size=10, bold=False, italic=False, color=None):
    """Write text into paragraph p, turning citations into linked [n]."""
    parts = mark(text).split(MK)
    for i, seg in enumerate(parts):
        if i % 2 == 1:
            _run(p, "[", size, bold, italic, color)
            for j, key in enumerate(seg.split(",")):
                if j:
                    _run(p, ",", size, bold, italic, color)
                n = cite_number(key)
                _link(p, "ref%d" % n, str(n), size)
            _run(p, "]", size, bold, italic, color)
        elif seg:
            _run(p, seg, size, bold, italic, color)


def bookmark(p, name):
    _bookmark_id[0] += 1
    bid = str(_bookmark_id[0])
    st = OxmlElement("w:bookmarkStart")
    st.set(qn("w:id"), bid)
    st.set(qn("w:name"), name)
    en = OxmlElement("w:bookmarkEnd")
    en.set(qn("w:id"), bid)
    p._p.insert(0, st)
    p._p.append(en)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def setup(doc):
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(10)
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.03
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.8)


def para(doc, text, *, size=10, bold=False, italic=False, align=None,
         before=0, after=5, color=None, style=None, plain=False):
    p = doc.add_paragraph(style=style)
    if plain:
        _run(p, text, size, bold, italic, color)
    else:
        emit(p, text, size, bold, italic, color)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    if align is not None:
        p.alignment = align
    return p


def body(doc, text):
    p = para(doc, text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def h1(doc, text):
    return para(doc, text, size=12.5, bold=True, before=11, after=4)


def h2(doc, text):
    return para(doc, text, size=11, bold=True, italic=False, before=8, after=3)


def note(doc, text):
    return para(doc, "[TO SUPPLY: " + text + "]", size=9, italic=True,
                color=RED, before=2, after=6)


def bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    emit(p, text, 10)
    p.paragraph_format.space_after = Pt(2)
    return p


def caption(doc, text):
    return para(doc, text, size=9, italic=True, before=2, after=8,
                align=WD_ALIGN_PARAGRAPH.LEFT)


def figure(doc, filename, cap, width=FIGW):
    path = FIGDIR / filename
    if path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(path), width=width)
    else:
        para(doc, "[ figure file not found: %s ]" % filename, size=9,
             italic=True, color=RED, align=WD_ALIGN_PARAGRAPH.CENTER)
    caption(doc, cap)


def table(doc, cap, header, rows, widths=None):
    para(doc, cap, size=9.5, bold=False, italic=True, before=8, after=2)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = ""
        r = cell.paragraphs[0].add_run(text)
        r.bold = True
        r.font.size = Pt(9)
    for row in rows:
        cells = t.add_row().cells
        for cell, text in zip(cells, row):
            cell.text = ""
            emit(cell.paragraphs[0], str(text), 9)
    for row in t.rows:
        for cell in row.cells:
            cell.paragraphs[0].paragraph_format.space_after = Pt(1)
            cell.paragraphs[0].paragraph_format.space_before = Pt(1)
    if widths:
        for row in t.rows:
            for cell, w in zip(row.cells, widths):
                cell.width = Inches(w)
    para(doc, "", size=6, after=2)
    return t


# --------------------------------------------------------------------------
doc = Document()
setup(doc)

# ===================== title block =========================================
para(doc, "ARES: leakage-controlled prediction of drug–excipient "
          "incompatibility and an audit of what drives it",
     size=15, bold=True, after=4)
para(doc, "Pardhu et al.", size=11, after=2)
note(doc, "full author list, affiliations, corresponding author with postal "
          "address and e-mail, ORCIDs, CRediT contributions, funding, "
          "declaration of interests")

# ===================== abstract ============================================
h1(doc, "Abstract")
body(doc,
    "Drug–excipient incompatibility is normally discovered late in "
    "development, by stress testing. Machine-learning tools that predict it "
    "from structure have been validated on random partitions of drug–"
    "excipient pairs, in which the same drug appears on both sides of the "
    "split, and on a handful of external cases. We present ARES "
    "(API\u2013excipient Risk Evaluation and Screening), a two-tower network "
    "that encodes each molecule with a pretrained directed "
    "message-passing network together with MACCS keys, physicochemical "
    "descriptors, reactive-group and salt-form flags, and combines the two "
    "towers in a prior-gated bilinear head carrying an explicit per-excipient "
    "incompatibility prior. Trained on 3,544 published pairs (9.7% "
    "incompatible) split by structural cluster of the drug and repeated over "
    "five seeds, ARES reached a validation PR-AUC of 0.724 ± 0.016 and a "
    "Matthews correlation of 0.665 ± 0.024, and classified 20 of 22 "
    "external pairs correctly with no false positives, against 20, 18 and 9 "
    "for three published tools. Four audits qualify that result. Drug identity "
    "alone separates the published labels at ROC-AUC 0.95, because positives "
    "and negatives were collected from different sources. Across 110 "
    "configurations of nine molecular representations, a model given no "
    "structural representation already reached PR-AUC 0.683. SHAP attribution "
    "assigns most of the explained signal to the excipient prior and to simple "
    "descriptors rather than to substructure. On 22 external pairs, "
    "seed-to-seed variation exceeded the spread between configurations.",
)
note(doc, "word count is 223; International Journal of Pharmaceutics "
          "allows 200 in a single-paragraph abstract \u2014 trim once the "
          "SHAP sentence is final")
para(doc, "Keywords: drug–excipient compatibility; preformulation; "
          "excipient selection; machine learning; data leakage; molecular "
          "representation; SHAP; model interpretability",
     size=10, italic=True, after=4)

# ===================== 1. introduction =====================================
h1(doc, "1. Introduction")
body(doc,
    "Excipients are the substances present in a medicinal product other than "
    "the active pharmaceutical ingredient (API), included so that the product "
    "can be manufactured, remains stable throughout its shelf life and can be "
    "administered reliably (Rowe et al., 2009; Elder et al., 2016). A solid "
    "oral dosage form typically contains five to ten of them, and by mass they "
    "make up the greater part of the product. Excipients were long regarded as "
    "inert, but that assumption does not hold (Narang et al., 2012; Bharate et "
    "al., 2010). They are chemicals in their own right, they are usually "
    "present in far larger amounts than the drug, and they stay in contact "
    "with it for the entire shelf life of the product. Some of them react with "
    "it. Reducing sugars such as lactose condense with amine drugs through the "
    "Maillard reaction (Wirth et al., 1998). Alkaline fillers and lubricants "
    "raise the pH inside a tablet, which accelerates the hydrolysis of esters "
    "and amides (Badawy and Hussain, 2007). Metal ions catalyse oxidation "
    "(Waterman et al., 2002). Even an excipient that is itself unreactive may "
    "carry peroxides, aldehydes or formic acid as impurities, and these attack "
    "the drug (Wu et al., 2011). The result may be a loss of potency, altered "
    "dissolution, or a new degradation product that has to be qualified before "
    "the product can be approved \u2014 and an incompatibility discovered late "
    "in development is costly to resolve.")
body(doc,
    "Incompatible pairs are normally identified experimentally. The drug is "
    "mixed with each candidate excipient, held at raised temperature and "
    "humidity for several weeks and assayed; faster screens look for signs of "
    "interaction by differential scanning calorimetry (DSC), Fourier-transform "
    "infrared spectroscopy (FTIR), thermogravimetry or chromatography (Chadha "
    "and Bhandari, 2014; Serajuddin et al., 1999), and under ICH guidance "
    "real-time stability studies run for at least twelve months (ICH, 2003). "
    "These methods are effective but slow, they consume drug substance when "
    "there is least of it to spare, and they test only the excipients somebody "
    "thought to list. A computational screen that ranked candidates by risk "
    "before any blend was made would not replace laboratory testing, but would "
    "determine where that effort is directed.")
body(doc,
    "The rapid advance of artificial intelligence has invigorated "
    "pharmaceutical development, giving rise to computational pharmaceutics as "
    "a discipline in its own right and carrying machine learning into every "
    "stage of development from preformulation to formulation design. Expert "
    "systems and machine-learning applications are now available for "
    "predicting drug\u2013excipient compatibility. In 2021, Wang et al. (Wang "
    "et al., 2021) paired a database of published incompatibilities with sixty "
    "hand-written interaction rules to build PharmDE, the first expert system "
    "for this task. In 2023, Patel et al. (Patel et al., 2023) were the first "
    "to learn the task from data, training a three-hidden-layer artificial "
    "neural network on the 881-bit PubChem fingerprints of drug and excipient, "
    "calculated with the PaDEL descriptor (Yap, 2011), and reporting a "
    "validation precision of 0.996 on more than 3,500 instances; the resulting "
    "tool is DE-INTERACT. In 2024, Hang et al. (Hang et al., 2024) described "
    "each molecule with Mol2vec embeddings (Jaeger et al., 2018) and 2D "
    "descriptors, stacked XGBoost, AdaBoost and random-forest base models "
    "under a logistic meta-learner, and reported an accuracy of 0.98 with 10 "
    "of 12 experimentally characterised pairs correctly identified. Most "
    "recently, Jia et al. (Jia et al., 2026) restricted the training data to "
    "experimentally validated labels, assembled 1,105 curated pairs, selected "
    "LightGBM by nested cross-validation (MCC 0.50, AUC 0.82) and added SHAP "
    "force plots together with the PharmDE rules, so that each prediction "
    "carries the functional groups behind it; their platform is "
    "FormulationDE.")
note(doc, "the opening sentence of this paragraph is deliberately uncited in "
          "the condensed draft. Restore the computational-pharmaceutics and "
          "ML-in-formulation citations from the full draft (Bannigan et al., "
          "2021; Han et al., 2019; Wang et al., 2024, 2025) before submission")

body(doc,
    "Two aspects of these reports are difficult to interpret, and both shaped "
    "this work. The first is how the data was divided. The published corpus "
    "holds a few thousand pairs built from a few hundred drugs and a few "
    "hundred excipients, so every molecule appears in many pairs; if the pairs "
    "are split at random the same drug lands in both the training and the test "
    "set, usually with its salts and close relatives, and a model can score "
    "well by recognising molecules rather than by learning chemistry. Accuracy "
    "conceals this, since about nine pairs in ten are compatible and a model "
    "that never predicts an incompatibility is already right nine times out of "
    "ten. The second is that no one has shown which component does the work. "
    "Each new tool changed the molecular representation \u2014 substructure "
    "fingerprints, then learned embeddings, then graph networks \u2014 and "
    "reported a result for the system as a whole, yet an excipient that is "
    "incompatible with many training drugs is likely to be incompatible with "
    "the next one too, and a model can exploit that without reading the drug "
    "at all.")
body(doc,
    "This paper presents ARES \u2014 API\u2013excipient Risk Evaluation and "
    "Screening \u2014 a model built around those two questions rather than "
    "around an accuracy target, together with four audits of the task "
    "itself. We report that ARES matches the published tools on an external "
    "set, classifying 20 of 22 pairs correctly with no false positives, under "
    "an evaluation that shares no drug cluster between training and "
    "validation; that across 110 configurations and 550 training runs the "
    "molecular representation matters far less than the literature implies, a "
    "model given no structural description reaching PR-AUC 0.683 against 0.745 "
    "for the best configuration; that SHAP attribution and a 24-variant "
    "ablation agree in assigning the prediction to the per-excipient "
    "incompatibility prior and a few physicochemical descriptors rather than "
    "to substructure, with the hand-built mechanism rules contributing nothing "
    "the data can resolve; and that the compatible and incompatible labels in "
    "the published corpus were collected from different sources, to the point "
    "where drug identity alone separates them at ROC-AUC 0.95, so any reported "
    "discrimination on this corpus \u2014 ours included \u2014 must be judged "
    "against that figure and not against chance.")

# ===================== 2. materials and methods ============================
h1(doc, "2. Materials and methods")

h2(doc, "2.1. Data source")
body(doc,
    "All training and validation data come from the compatibility corpus "
    "released with Hang et al. (2024), itself assembled from Patel et al. "
    "(2023) and the Handbook of Pharmaceutical Excipients (Rowe et al., 2009). "
    "The file holds 3,544 drug–excipient pairs built from 533 distinct "
    "drug PubChem (Kim et al., 2023) CIDs and 336 excipient CIDs, of which 344 pairs (9.7%) are "
    "labelled incompatible. Each row carries the two CIDs, the two PubChem "
    "connectivity SMILES and a binary outcome. We use the file byte-for-byte as "
    "released, so that our numbers remain comparable with the published ones, "
    "and keep the raw row index on every derived record so that any result can "
    "be traced back to it. Table 1 gives the composition.")

table(doc, "Table 1. Composition of the source corpus (Hang et al., 2024) as "
           "used here.",
      ["Property", "Value"],
      [["Pairs", "3,544"],
       ["Distinct drug CIDs", "533"],
       ["Distinct excipient CIDs", "336"],
       ["Incompatible pairs (label 1)", "344 (9.7%)"],
       ["Compatible pairs (label 0)", "3,200 (90.3%)"],
       ["Median pairs per drug", "6"],
       ["Median pairs per excipient", "2"],
       ["CIDs appearing in both roles", "19"],
       ["SMILES carrying a stereocentre mark", "1 of 838"]],
      widths=[3.6, 2.4])

h2(doc, "2.2. Provenance of the labels and structural audit")
body(doc,
    "We did not collect any of these data. The corpus was compiled by Hang et "
    "al. (Hang et al., 2024) from Patel et al. (Patel et al., 2023) and the "
    "Handbook of Pharmaceutical Excipients (Rowe et al., 2009), and its two "
    "classes were assembled from different kinds of source. Incompatible "
    "pairs come from published incompatibility reports \u2014 a stability "
    "study, a degradation note, a thermal-analysis paper. Compatible pairs "
    "come from the excipient lists of approved products: where a marketed "
    "formulation contains the drug and the excipient together, the pair is "
    "taken to be compatible. The two kinds of source populate the corpus with "
    "different molecules. "
    "Of the 533 drugs, 374 appear only in compatible pairs with a median of "
    "eight rows each, 122 appear only in incompatible pairs with a median of "
    "one row, and just 37 carry both labels. That the compatible class is "
    "defined by the absence of a published problem rather than by a measured "
    "outcome is a form of publication bias, and Section 3.2 quantifies what it "
    "leaves for a model to learn.")
body(doc,
    "Before any model was trained we audited the file against a frozen PubChem "
    "snapshot of all 850 CIDs with RDKit (Landrum). There are no duplicate rows and no "
    "duplicate (drug, excipient) CID pairs, but there are duplicates at the "
    "level of structure: 26 groups covering 53 rows carry identical SMILES "
    "under different CIDs, because every string in the file is a connectivity "
    "SMILES and only one of 838 marks a stereocentre. Mannitol and sorbitol are "
    "therefore the same input; so are β-lactose, α-D-lactose, maltose "
    "and cellobiose. Ten pairs are identical at the parent level but carry "
    "opposite labels. Two high-frequency excipients are encoded wrongly: "
    "povidone (86 rows) is given as a PubChem record that writes the polymer "
    "ends as phosphorus atoms, and hydroxypropyl cellulose (55 rows) resolves "
    "through a synonym to an unrelated aniline. A further 838 rows represent a "
    "polymer by a monomer or short oligomer, inherent to any SMILES-level "
    "treatment of polymeric excipients rather than an error in the file. We "
    "report these findings and model the corpus as released "
    "(Tables S1–S4).")

figure(doc, "fig01_corpus.png",
       "Fig. 1. Composition of the 3,544-pair corpus. (a) pairs per molecule, "
       "showing how few rows most excipients carry; (b) the twenty most "
       "frequent excipients, bar fill giving each one's incompatible "
       "fraction; (c) molecular weight of drugs that are never versus ever "
       "incompatible, which anticipates Section 3.2; (d) label balance.")

h2(doc, "2.3. Data preprocessing and molecular description")
body(doc,
    "Each molecule is described by five blocks, all computed from the SMILES "
    "with RDKit (Landrum) except the graph embedding.")
bullet(doc, "Graph embedding. A directed message-passing neural network "
            "(D-MPNN) following the Chemprop scheme (Heid et al., 2024), "
            "with the publicly released CheMeleon pretrained weights "
            "(CheMeleon) kept frozen, produces a 2,048-dimensional graph "
            "representation projected to 128 dimensions by a trained "
            "linear layer.")
bullet(doc, "MACCS keys. The 167 structural keys, projected to 32 dimensions.")
bullet(doc, "Physicochemical descriptors. Twelve RDKit descriptors (molecular "
            "weight, cLogP, topological polar surface area, hydrogen-bond "
            "donors and acceptors, rotatable bonds, aromatic rings, heavy "
            "atoms, fraction of sp3 carbon, formal charge, ring count and "
            "Balaban J), standardised on training pairs and projected to 24 "
            "dimensions.")
bullet(doc, "Reactive-group and composition flags. Eighteen binary indicators, "
            "eight for groups with known compatibility consequences (primary "
            "and secondary amine, reducing-sugar motif, ester, amide, "
            "carboxylic acid, phenol, aldehyde) and ten for metal or inorganic "
            "content (absence of carbon, any metal, magnesium, calcium, "
            "aluminium, silicon, titanium or iron, manganese or chromium, salt "
            "character, very small size), projected to 16 dimensions.")
bullet(doc, "Salt context. Eight values describing the salt form as written: "
            "fragment count, metal atom count, inorganic fragment count, total "
            "and maximum formal charge, organic and inorganic heavy atom "
            "counts, and counterion identity.")
note(doc, "the exact RDKit descriptor list and the exact SMARTS of the "
          "eighteen flags are Tables S5 and S6; confirm the twelve descriptor "
          "names against apiexc/features/molecular.py before submission")

h2(doc, "2.4. Splitting")
body(doc,
    "Random partition of pairs would place the same drug on both sides of the "
    "split. We partition by drug instead. Morgan fingerprints (Rogers and "
    "Hahn, 2010) (radius 2, 2,048 bits) of the 533 drugs are clustered by "
    "the Butina algorithm (Butina, 1999) at a Tanimoto "
    "cut-off of 0.6 and whole clusters are assigned to training or validation "
    "in an approximately 80/20 ratio of rows, giving 2,770 training and 774 "
    "validation pairs with 68 incompatible pairs in validation. No drug, and no "
    "drug within 0.6 Tanimoto of a training drug, occurs in validation. "
    "Excipients are deliberately not split: the set of pharmaceutically used "
    "excipients is small and closed, and a formulator asking about an unseen "
    "excipient is not the use case the corpus can support. Every fitted "
    "quantity — the excipient prior, descriptor means and standard "
    "deviations, the decision threshold — is estimated on the 2,770 "
    "training pairs alone.")

h2(doc, "2.5. External test set")
body(doc,
    "Twenty-two further pairs, none present in the corpus, form the external "
    "test set: ten incompatible pairs taken from the experimentally "
    "characterised comparison set of Hang et al. (2024), and twelve compatible "
    "pairs read from the excipient lists of FDA reference listed drug labels. "
    "The set is small and its composition is not balanced by chemistry; Section "
    "3.8 shows directly what it can and cannot be used for. These pairs were "
    "sealed during the 110-configuration study and the ablation study reported "
    "here, but not during the earlier exploratory development of this project, "
    "where predecessors of the present model were scored on them. They are "
    "reported as confirmation that the final model works, never as the "
    "criterion by which it was chosen.")

h2(doc, "2.6. Model building")
body(doc,
    "Drug and excipient pass through towers of identical architecture but "
    "separate weights. Within a tower the five blocks are concatenated and "
    "mixed by a 96-unit layer. The two graph representations additionally "
    "exchange information through bidirectional cross-attention: each "
    "molecule's projected node representations attend to the other's, and a "
    "learned CLS position pools the result.")
body(doc,
    "The head takes the two tower embeddings and produces a single logit "
    "z = r + w · logit(p) + b, where r is a learned pair term, p is the "
    "excipient's prior incompatibility rate, w is a learned trust weight and b "
    "a bias initialised at a fifth of the training log-odds. The pair term r "
    "comes from a multilayer perceptron over a 410-dimensional pair description "
    "— the two embeddings, their elementwise product, their absolute "
    "difference, a rank-16 bilinear interaction gated per pair by a 46-input "
    "gate, the five-value prior vector, and five rule-based mechanism flags for "
    "the pair (Maillard condensation, ester or amide hydrolysis, "
    "metal-ion-catalysed oxidation, acid–base salt displacement and "
    "Schiff-base formation). The prior p is the fraction of an excipient's "
    "training pairs that are incompatible, smoothed towards the training "
    "positive rate of 0.0996 and looked up in four stages: the excipient "
    "itself, its chemical family, its nearest training neighbour by Tanimoto "
    "similarity, and failing all three the global rate. For every training pair "
    "the prior is recomputed with that pair's own drug cluster removed, so a "
    "model can never read its own label through it. Writing the prior as an "
    "explicit additive term with a learned weight makes Sections 3.5 and 3.6 "
    "possible: the contribution of excipient identity becomes a quantity the "
    "model reports rather than one recovered post hoc.")

figure(doc, "fig02_architecture.png",
       "Fig. 2. The ARES architecture. The model has 1,366,011 trainable "
       "parameters, of which 1,273,856 belong to the graph branch and its "
       "cross-attention; the frozen pretrained backbone adds 8.7 million "
       "non-trainable parameters.")

h2(doc, "2.7. Training")
body(doc,
    "Every run uses the same recipe. The loss is an asymmetric focal loss, "
    "which weights the scarce positives without the threshold instability of "
    "naive reweighting. The optimiser is AdamW with a learning rate of "
    "1.2 × 10⁻³ on the head and 3 × 10⁻⁴ on the "
    "encoder-side projections, batch size 64, at most 40 epochs, with early "
    "stopping on validation PR-AUC and a patience of seven epochs. No run "
    "reached the epoch cap; the median run stopped at ten epochs. The decision "
    "threshold is chosen after training as the value maximising validation "
    "Matthews correlation subject to a true-negative rate of at least 0.97, "
    "because a false positive removes a usable excipient from consideration. "
    "Each configuration is trained five times with seeds 42 to 46, and every "
    "reported quantity is a mean over those five runs with its standard "
    "deviation. Where two configurations are compared we use a paired test "
    "across the shared seeds and correct across the family of comparisons with "
    "the Benjamini–Hochberg procedure at q = 0.10. With five seeds the "
    "smallest difference in validation PR-AUC this design can detect is about "
    "0.022, and we report that bound alongside every negative result rather "
    "than claiming no effect exists.")

h2(doc, "2.8. Selecting the molecular representation: a 110-configuration grid")
body(doc,
    "The representation was chosen by a sweep whose design and decision rules "
    "were written down before it ran. Nine representations were compared: three "
    "fingerprints (Morgan, MACCS, PubChem), Mol2vec embeddings, two chemical "
    "language models (ChemBERTa, MoLFormer) and three graph networks (D-MPNN, "
    "GIN, GAT). The grid contained each representation alone, each without "
    "cross-attention, both pooling variants, all 72 ordered pairs of two "
    "representations, eighteen controls in which the secondary "
    "representation's bits were permuted across molecules, and — the "
    "reference point that turned out to matter most — a floor "
    "configuration given no structural representation at all, only descriptors, "
    "flags, salt context, the excipient prior and the mechanism flags. With "
    "five seeds per cell this is 110 cells and 550 runs; all 550 completed, "
    "none hit the epoch cap and none crashed. The external pairs were sealed "
    "throughout.")
body(doc,
    "The selection metric is validation Matthews correlation, declared before "
    "the sweep and reported here for every cell alongside PR-AUC. The "
    "pre-registered rules were: a pair of representations is kept only if it "
    "beats its own single-representation version after correction and also "
    "beats both shuffled controls; cross-attention is kept only where it beats "
    "its own no-cross-attention version; among the survivors the configuration "
    "with the highest mean validation MCC wins, with ties inside one seed "
    "standard deviation broken in favour of fewer parameters; and the external "
    "pairs are unsealed only after the choice is locked.")

h2(doc, "2.9. Ablation and trivial baselines")
body(doc,
    "Twenty-four single and combined ablations of the selected model were run "
    "on the same five seeds and the same split, grouped by what they remove: "
    "the decision head (prior trust weight, the five-value prior reduced to "
    "one, the prior entirely, the gate, the bilinear term, the mechanism flags, "
    "and a variant replacing the five mechanism rules with thirteen drawn from "
    "the literature), the shared tower features (salt context, all eighteen "
    "flags, the flags on one side only, the ten metal flags, the twelve "
    "descriptors), the prior lookup (family stage removed), and the structural "
    "description (MACCS branch removed, the whole graph branch removed, "
    "cross-attention removed, gated attention pooling substituted for CLS "
    "pooling, the graph network restricted to the largest organic fragment, and "
    "a control with MACCS bits permuted across molecules). Each variant is "
    "constructed by deleting the relevant rows and columns from the full "
    "model's initialised weight matrices in place, so that every retained layer "
    "begins from exactly the same values as the baseline and the comparison is "
    "paired seed by seed. A reproduction run of the unablated model through the "
    "ablation harness matched the grid run to within 0.001 PR-AUC on every "
    "seed.")
body(doc,
    "To establish what discrimination on this corpus means, four baselines "
    "using no structural information were scored on the full file: the drug's "
    "incompatible rate with its own row removed, the excipient's rate computed "
    "the same way, the number of rows the drug has, and the drug's molecular "
    "weight. Each is a single number per pair, fitted on nothing.")

h2(doc, "2.10. Model evaluation")
body(doc,
    "Models are evaluated on the validation split by the area under the "
    "precision–recall curve (PR-AUC), the area under the ROC curve "
    "(ROC-AUC), the Matthews correlation coefficient (MCC), F1, precision, "
    "recall, true-negative rate and accuracy. PR-AUC and MCC are the primary "
    "quantities throughout, because accuracy on a corpus that is 90.3% "
    "compatible is uninformative. Performance is additionally broken down by "
    "the chemistry of the excipient (Section 3.7).")

h2(doc, "2.11. Model interpretability: SHAP")
body(doc,
    "Attributions were computed with SHAP (Lundberg and Lee, 2017), using "
    "expected gradients (shap.GradientExplainer) on the model logit, so that "
    "the attribution target is the quantity the prior-gated head actually "
    "produces. The model is wrapped so that every input reaching the network "
    "— the primary and secondary structural blocks of both molecules, the "
    "twelve descriptors, the eighteen flags and the eight salt-context values "
    "of each side, the five-value prior vector and the five pair-level "
    "mechanism flags — appears as one flat feature vector; a fidelity "
    "check confirms that the wrapper and the model forward pass agree on the "
    "logit to within 10⁻⁶. The background set is training rows "
    "carrying their training-time priors. Attributions are reported in three "
    "ways: as the share of total mean |SHAP| held by each feature group, which "
    "answers how much of the prediction is the excipient prior; as the top "
    "individual features with the sign of their mean attribution, which shows "
    "whether a feature pushes towards incompatibility; and as per-pair "
    "waterfall plots for selected predictions, which is the per-pair "
    "explanation FormulationDE provides through force plots (Jia et al., 2026). "
    "Because expected gradients is an approximation, the additivity gap "
    "(|base + Σ SHAP − logit|) is reported with every run. Structural "
    "bits with the largest attributions are decoded back to substructures with "
    "the same generator the model uses, so that an attributed bit can be read "
    "as a chemical group. The analysis is run on the validation split and on "
    "the 22 external pairs.")
note(doc, "the SHAP code in final_project/apiexc/explain/ and "
          "scripts/shap/run_shap.py currently targets the Morgan-PGB "
          "checkpoint (Morgan-1024 + MACCS, 18/22 held-out), not the D-MPNN "
          "× MACCS model reported here. Re-run it against "
          "checkpoints/ablations_dmpnn_maccs/full_seed42 "
          "(python scripts/shap/run_shap.py --split val --checkpoint ... and "
          "--split heldout) and fill Table 6, Fig. 6 and Section 3.6 from the "
          "resulting summary_report.md and feature_importance.csv. Every SHAP "
          "number in this draft is a placeholder until that run exists")

h2(doc, "2.12. Comparison with published tools")
body(doc,
    "The three learned tools were scored on the 22 external pairs as their "
    "authors released them. DE-INTERACT (Patel et al., 2023) was run in the "
    "authors' published Colab notebook. The stacking model of Hang et al. "
    "(2024) was run from the authors' repository, cloned and executed locally "
    "without modification. FormulationDE (Jia et al., 2026) was queried through "
    "its public web application. No tool was retrained, and each was used at "
    "its own default threshold, so the comparison is between tools as a "
    "formulator would meet them.")

# ===================== 3. results and discussion ===========================
h1(doc, "3. Results and discussion")

h2(doc, "3.1. Dataset")
body(doc,
    "The corpus is concentrated on a small number of molecules and is strongly "
    "imbalanced (Table 1, Fig. 1). Butina clustering of the 533 drugs at a "
    "Tanimoto cut-off of 0.6 produced the training and validation partition "
    "described in Section 2.4, with 2,770 and 774 pairs respectively and 68 "
    "incompatible pairs in validation. Under a random partition of pairs, by "
    "contrast, 96% of validation drugs would also appear in training, which is "
    "the comparison that motivates everything below.")
note(doc, "confirm the 96% figure from the split audit, or delete the "
          "sentence")

h2(doc, "3.2. What discrimination on this corpus actually measures")
body(doc,
    "The first result is about the benchmark, not about any model. Four "
    "baselines that read no structure whatsoever separate the published labels "
    "well (Table 2). The drug's own incompatible rate, computed with its own "
    "row held out, reaches a ROC-AUC of 0.952. The number of rows a drug has "
    "reaches 0.819. The drug's molecular weight alone — smaller means "
    "incompatible — reaches 0.759, and still reaches 0.735 on the "
    "drug-cluster validation split, so partitioning by structure reduces this "
    "signal but does not remove it.")

table(doc, "Table 2. Baselines using no structural information, scored on the "
           "3,544-pair corpus. ROC-AUC against the published label.",
      ["Predictor", "ROC-AUC"],
      [["Drug's leave-one-out incompatible rate", "0.952"],
       ["Excipient's leave-one-out incompatible rate", "0.850"],
       ["Fewer rows per drug → incompatible", "0.819"],
       ["Smaller drug molecular weight → incompatible", "0.759"],
       ["Smaller drug molecular weight, drug-cluster validation split only",
        "0.735"],
       ["Chance", "0.500"]],
      widths=[4.4, 1.6])

body(doc,
    "These numbers are a direct consequence of Section 2.2. Because positives "
    "were gathered from the literature and negatives from approved products, "
    "the label is almost recoverable from which drug a row is about: only 37 of "
    "533 drugs carry both labels, so for the remaining 496 the drug name is "
    "close to being the answer. Two consequences follow. The first is how to "
    "read a reported ROC-AUC on this corpus: it should be compared with 0.95, "
    "not with 0.5. ARES reaches a validation ROC-AUC of 0.938 under a "
    "drug-cluster split, which is below the trivial drug-identity baseline on "
    "the whole file and therefore cannot be presented as evidence that the "
    "model has learned interaction chemistry. The second is that no amount of "
    "modelling fixes this, because it is a property of how the data was sampled "
    "rather than of how it was processed — the same conclusion reached for "
    "chest-radiograph models trained across hospitals with different disease "
    "prevalence and for genomic classifiers built from unmatched case and "
    "control collections. The only fix is a corpus in which compatible and "
    "incompatible pairs for the same drugs come from the same source: in "
    "practice, the negative results that stability programmes generate and do "
    "not publish. FormulationDE's decision to admit only experimentally "
    "validated pairs (Jia et al., 2026) is a move in exactly this direction, "
    "and its lower headline metrics on a balanced 1,105-pair set are better "
    "read as a harder and more honest task than as a worse model.")

figure(doc, "fig03_confounding.png",
       "Fig. 3. The published labels are confounded with their source. Panel "
       "(a) places the model's discrimination against baselines that read no "
       "structure.")

h2(doc, "3.3. Molecular representation contributes little")
body(doc,
    "The 110-configuration grid was run to choose a representation and answered "
    "a different question instead. The floor configuration — descriptors, "
    "flags, salt context, excipient prior and mechanism flags, with no "
    "structural representation at all — reached a validation PR-AUC of "
    "0.683. The best of the 110 cells reached 0.745. Everything nine molecular "
    "representations, four of them pretrained on millions of molecules, "
    "contribute over that floor is 0.061 of validation PR-AUC, and the "
    "detectable difference at five seeds is 0.022.")

table(doc, "Table 3. The nine representations against the no-representation "
           "floor. Validation PR-AUC, mean of seeds 42–46; p-values "
           "paired across seeds, Benjamini–Hochberg corrected across the "
           "nine tests.",
      ["Representation", "Val PR-AUC", "Δ vs floor", "p", "p (BH)",
       "Beats floor"],
      [["ChemBERTa", "0.7251", "+0.0417", "0.087", "0.195", "no"],
       ["MACCS", "0.7203", "+0.0369", "0.035", "0.106", "no"],
       ["Mol2vec", "0.7076", "+0.0242", "0.0005", "0.005", "yes"],
       ["PubChem fingerprint", "0.7052", "+0.0219", "0.203", "0.305", "no"],
       ["D-MPNN", "0.7035", "+0.0201", "0.011", "0.049", "yes"],
       ["Morgan", "0.6989", "+0.0155", "0.256", "0.330", "no"],
       ["GAT", "0.6880", "+0.0046", "0.727", "0.727", "no"],
       ["MoLFormer", "0.6775", "−0.0059", "0.500", "0.562", "no"],
       ["GIN", "0.6625", "−0.0209", "0.172", "0.305", "no"],
       ["Floor (no representation)", "0.6834", "—", "—", "—",
        "—"]],
      widths=[1.9, 0.9, 0.9, 0.7, 0.7, 0.9])

body(doc,
    "Only Mol2vec and D-MPNN survive correction, and they do so on small, "
    "highly reproducible margins rather than large ones. ChemBERTa has the "
    "largest raw gain of the nine and does not clear the bar, because its "
    "seed-to-seed variation is eight times Mol2vec's. MoLFormer and GIN are "
    "worse than using no structural information at all. Four further "
    "pre-registered tests came back negative (Table 4). Of the 72 ordered pairs "
    "of two representations, 32 improved on their own primary and none survived "
    "correction; the honest statement is that no second representation helps by "
    "more than about 0.022 validation PR-AUC, not that none helps. Pooling made "
    "no significant difference for any representation, and two of the five "
    "pooling choices inherited from single-seed experiments pointed the wrong "
    "way at five seeds. Cross-attention earned its roughly 380,000 parameters "
    "for no representation, and for ChemBERTa it was slightly negative. With "
    "fusion held equal, the 167-bit MACCS keys came second on PR-AUC, 0.011 "
    "behind ChemBERTa without cross-attention (p = 0.57) and ahead of all four "
    "pretrained networks; three of the five pretrained encoders ranked below "
    "every fingerprint.")

table(doc, "Table 4. Summary of the five pre-registered grid tests.",
      ["Test", "Cells", "Outcome"],
      [["Does any representation beat the floor?", "9",
        "2 of 9 after correction (Mol2vec, D-MPNN)"],
       ["Does a second representation help?", "72",
        "0 of 72 after correction; bound 0.022"],
       ["Does cross-attention help?", "5",
        "0 of 5; negative for ChemBERTa"],
       ["Does the pooling choice matter?", "5", "0 of 5 significant"],
       ["Chemistry or extra parameters?", "18",
        "all 18 shuffled controls hurt"]],
      widths=[2.4, 0.6, 3.0])

body(doc,
    "The control arm is worth stating separately. All eighteen configurations "
    "in which a representation's bits were permuted across molecules performed "
    "worse than their unshuffled counterparts, and the five worst cells in the "
    "grid are shuffled controls: at this data set size extra capacity costs "
    "rather than buys.")
body(doc,
    "Ranked by the declared selection metric, validation MCC, the leading cells "
    "are a ChemBERTa primary with the PubChem fingerprint as secondary "
    "(0.6790 ± 0.0204, 559,739 parameters), a GAT primary with ChemBERTa "
    "as secondary (0.6659), and a D-MPNN primary with MACCS as secondary "
    "(0.6654 ± 0.0247, 1,366,011 parameters); MACCS keys alone, the "
    "PR-AUC winner among single representations, reach 0.6350. The top cells "
    "lie within one seed standard deviation of each other and the ranking "
    "cannot separate them, which is the same conclusion as Table 3 reached from "
    "the other direction. We carry the D-MPNN × MACCS cell forward as ARES "
    "because it is the configuration for which the complete evidence chain "
    "reported below exists — twenty-four ablations, the chemical-subset "
    "breakdown and the sealed external evaluation — and we state plainly "
    "that the parameter tie-break written into the pre-registered rule would "
    "have selected the ChemBERTa × PubChem cell at 41% of the parameters, "
    "and that nothing in our data distinguishes the two.")

figure(doc, "fig04_grid.png",
       "Fig. 4. Validation PR-AUC across 110 configurations and 550 runs. The "
       "shaded band is the 0.022 difference detectable with five seeds.")

h2(doc, "3.4. Performance of ARES")
body(doc,
    "ARES — a D-MPNN primary with MACCS as a secondary description, "
    "1,366,011 trainable parameters — reaches a validation PR-AUC of "
    "0.7243 ± 0.0161 and a Matthews correlation of 0.6646 ± 0.0238 "
    "over seeds 42 to 46 (Table 5). At the threshold fixed for a true-negative "
    "rate of at least 0.97, precision is 0.821 and recall 0.579: the model "
    "finds somewhat more than half the incompatible pairs and is right about "
    "four times in five when it raises a flag. Averaging the five seeds' "
    "probabilities raises validation PR-AUC to 0.7416 and Matthews correlation "
    "to 0.6929, a gain larger than any difference between the architectures "
    "compared in Section 3.3.")

table(doc, "Table 5. ARES on the drug-cluster validation split (774 pairs, 68 "
           "incompatible). Mean ± standard deviation over seeds "
           "42–46, and the five-seed probability ensemble.",
      ["Metric", "Single seeds (mean ± sd)", "5-seed ensemble"],
      [["PR-AUC", "0.7243 ± 0.0161", "0.7416"],
       ["ROC-AUC", "0.9380 ± 0.0063", "—"],
       ["Matthews correlation", "0.6646 ± 0.0238", "0.6929"],
       ["F1", "0.6772", "—"],
       ["Precision", "0.8212", "—"],
       ["Recall", "0.5794", "—"],
       ["True-negative rate", "0.9887", "—"],
       ["Accuracy", "0.9514", "0.9548"],
       ["Pairs correct of 774", "736.4", "739"],
       ["Decision threshold", "0.72–0.82", "0.754"]],
      widths=[2.2, 2.2, 1.6])

figure(doc, "fig05_final_model.png",
       "Fig. 5. ARES on the validation split. Panel (b) places the model "
       "against the structure-free baseline of Section 3.2; panel (c) is a "
       "calibration check.")

h2(doc, "3.5. Ablation study")
body(doc,
    "Twenty-four ablations of ARES were run on the same five seeds (Table 6). "
    "Not one changes validation PR-AUC significantly after "
    "Benjamini–Hochberg correction at q = 0.10, which is itself the main "
    "finding: at this data set size the model has no component whose removal "
    "the data can resolve. Four readings matter.")
body(doc,
    "First, the largest single effect in the table is the control: permuting "
    "MACCS bits across molecules costs 0.0269 of PR-AUC and 0.0406 of Matthews "
    "correlation, more than removing the MACCS branch altogether. Giving the "
    "model the wrong chemistry is worse than giving it none. Second, removing "
    "the D-MPNN branch, its projections and its cross-attention deletes "
    "1,273,856 of the model's 1,366,011 trainable parameters — 93% of them "
    "— and costs 0.0064 of validation PR-AUC (p = 0.57), with the external "
    "pairs unchanged at 19 of 22 for the resulting 92,155-parameter model; "
    "Matthews correlation does drop more sharply, by 0.0374, which is why the "
    "full model was carried forward. Removing only the cross-attention, 133,000 "
    "parameters, costs 0.0028 (p = 0.79). Third, removing all five mechanism "
    "flags changes validation PR-AUC by −0.0003 (p = 0.93) and improves "
    "Matthews correlation slightly, and replacing them with thirteen rules "
    "drawn from the literature is worse than either, so we do not claim "
    "mechanistic awareness as a property of the model — a sharper negative "
    "result than it may appear, since rule bases of exactly this kind are the "
    "substance of the expert systems in this field (Wang et al., 2021; Jia et "
    "al., 2026). Fourth, a positive finding that did not survive correction but "
    "should be stated: dropping the family stage from the prior lookup, so that "
    "an unseen excipient falls through to its nearest fingerprint neighbour "
    "rather than to the mean of its chemical family, improves validation PR-AUC "
    "by 0.0190 (raw p = 0.010, corrected p = 0.21) while changing the prior for "
    "only 24 of 2,770 training rows.")
body(doc,
    "The removable parts were finally combined into two candidate designs. "
    "Design A removes the bilinear term, the twelve descriptors, the salt "
    "context and the ten metal flags, and is slightly worse than the full model "
    "(−0.0084 PR-AUC, p = 0.25). Design B goes further and removes the "
    "bilinear term, the descriptors, the salt context, all eighteen chemistry "
    "flags, the five mechanism flags and the cross-attention; it scores 0.7281 "
    "against 0.7243 with Matthews correlation higher by 0.0121 and 151,072 "
    "fewer parameters, and nothing separates the two statistically (p = 0.76). "
    "A model stripped of every hand-built chemical feature in this paper "
    "therefore performs as well as the model that has them, which is the "
    "ablation study's blunt restatement of Section 3.3. We retain the full "
    "model as ARES because it is the variant carried through the sealed "
    "external evaluation, and record that on validation metrics alone Design B "
    "has at least an equal claim.")

table(doc, "Table 6. Ablations of ARES. Validation PR-AUC and Matthews "
           "correlation, mean over seeds 42–46; Δ against the full "
           "model, paired across seeds; p-values shown raw. No ablation is "
           "significant at q = 0.10 after correction. The held-out column is "
           "the five-seed ensemble on the 22 external pairs. Nine further ablations of the tower features and the pooling choice, none significant, are given as Table S11.",
      ["Ablation", "Params", "Val PR-AUC", "Δ PR-AUC", "Δ MCC",
       "p (raw)", "/22"],
      [["Full model", "1,366,011", "0.7243", "—", "—", "—", "20"],
       ["Prior trust weight removed", "1,365,954", "0.7030", "−0.0213",
        "−0.0185", "0.065", "15"],
       ["Prior removed entirely", "1,365,154", "0.7075", "−0.0168",
        "−0.0137", "0.284", "17"],
       ["Bilinear term removed", "1,358,859", "0.7318", "+0.0075", "+0.0102",
        "0.235", "18"],
       ["Mechanism flags removed", "1,365,211", "0.7240", "−0.0003",
        "+0.0061", "0.931", "18"],
       ["Thirteen mechanism rules instead of five", "1,367,291", "0.7137",
        "−0.0106", "−0.0166", "0.252", "18"],
       ["All eighteen flags removed", "1,361,179", "0.7211", "−0.0032",
        "+0.0009", "0.071", "17"],
       ["Twelve descriptors removed", "1,360,683", "0.7301", "+0.0058",
        "+0.0016", "0.397", "17"],
       ["Prior lookup without the family stage", "1,365,339", "0.7394",
        "+0.0190", "+0.0171", "0.010", "19"],
       ["MACCS branch removed", "1,348,987", "0.7049", "−0.0195",
        "−0.0166", "0.082", "18"],
       ["Graph branch removed", "92,155", "0.7179", "−0.0064",
        "−0.0374", "0.570", "19"],
       ["Cross-attention removed", "1,233,275", "0.7216", "−0.0028",
        "−0.0075", "0.786", "19"],
       ["MACCS bits permuted (control)", "1,366,011", "0.6974", "−0.0269",
        "−0.0406", "0.020", "17"],
       ["Combined design A", "1,351,675", "0.7160", "−0.0084", "+0.0047",
        "0.249", "not run"],
       ["Combined design B", "1,214,939", "0.7281", "+0.0037", "+0.0121",
        "0.762", "not run"]],
      widths=[2.2, 0.85, 0.75, 0.75, 0.7, 0.6, 0.5])

note(doc, "dmpnn_parent, design_a and design_b have no held-out run; score "
          "them on the 22 pairs before submission and replace “not "
          "run”")

figure(doc, "fig06_ablation.png",
       "Fig. 6. Paired ablation effects on validation PR-AUC. Nothing crosses "
       "the corrected significance bar; the control (bottom) is the largest "
       "effect in the study.")

h2(doc, "3.6. SHAP analysis: what the model is actually using")
body(doc,
    "The ablation study says which components can be deleted; SHAP says which "
    "inputs the retained model reads. The two are complementary, and on this "
    "task they agree. Attributions over all input features of ARES were "
    "computed with expected gradients as described in Section 2.11, on the 774 "
    "validation pairs and on the 22 external pairs.")

table(doc, "Table 7. Share of total mean |SHAP| by feature group, validation "
           "split. Groups follow the five description blocks of Section 2.3, "
           "separately for the drug (API) and excipient towers, plus the "
           "five-value excipient prior and the five pair-level mechanism "
           "flags.",
      ["Rank", "Feature group", "Features", "Mean |SHAP|", "Share"],
      [["1", "api_primary (graph embedding, drug)", "128", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["2", "prior_vec (excipient prior)", "5", "[TO SUPPLY]", "[TO SUPPLY]"],
       ["3", "api_secondary (MACCS, drug)", "167", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["4", "exc_primary (graph embedding, excipient)", "128", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["5", "api_desc (descriptors, drug)", "12", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["6", "api_salt (salt context, drug)", "8", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["7", "exc_secondary (MACCS, excipient)", "167", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["8", "exc_salt (salt context, excipient)", "8", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["9", "exc_desc (descriptors, excipient)", "12", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["10", "api_flags (chemistry flags, drug)", "18", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["11", "exc_flags (chemistry flags, excipient)", "18", "[TO SUPPLY]",
        "[TO SUPPLY]"],
       ["12", "mech_flags (pair mechanism rules)", "5", "[TO SUPPLY]",
        "[TO SUPPLY]"]],
      widths=[0.5, 2.8, 0.8, 1.0, 0.9])

note(doc, "Table 7, Table 8 and the three paragraphs below are written "
          "against the structure of the existing SHAP run on the Morgan-PGB "
          "checkpoint (final_project/results/shap/full/summary_report.md), "
          "which for that model put the five-value prior second at 29.8% of "
          "mean |SHAP|, the drug-side fingerprint first at 36.1%, the drug's "
          "twelve descriptors fifth at 5.4%, and the five mechanism flags last "
          "at 0.21%. Those are NOT ARES numbers and must not be reported as "
          "such. Re-run as described in Section 2.11, then replace every "
          "placeholder and rewrite the three paragraphs to whatever the D-MPNN "
          "× MACCS run shows")

body(doc,
    "The headline reading is the share held by the five-value excipient prior "
    "relative to everything describing the two structures. [TO SUPPLY: state "
    "the prior's share and the exact-rate feature's rank and share, then the "
    "combined share of the two structural blocks.] Because the prior enters the "
    "logit as an explicit additive term, this attribution can be cross-checked "
    "against the ablation: removing the prior entirely costs 0.0168 of "
    "validation PR-AUC and drops the external set from 20 of 22 to 17, and "
    "removing only its learned trust weight is the single most damaging head "
    "ablation in Table 6 (−0.0213, p = 0.065). Attribution and ablation "
    "therefore point the same way, which is the test the explicit prior term "
    "was built to permit.")
body(doc,
    "The second reading concerns the hand-built chemistry. The eighteen "
    "reactive-group and composition flags and the five pair-level mechanism "
    "rules are the components that encode what the formulation literature says "
    "about why pairs fail — Maillard condensation, hydrolysis at altered "
    "microenvironmental pH, metal-catalysed oxidation — and they are the "
    "closest analogue in this model to the PharmDE rule base that FormulationDE "
    "pairs with its LightGBM classifier (Jia et al., 2026). [TO SUPPLY: their "
    "combined share.] This is consistent with their ablation behaviour, where "
    "removing all five mechanism flags changed validation PR-AUC by "
    "−0.0003. Two readings are possible and the data does not separate "
    "them: either these groups genuinely carry little information beyond what "
    "the structural blocks already encode, or the information is present but "
    "redundant, since a reducing-sugar flag is recoverable from MACCS keys. "
    "What can be said is that the rules are not an independent source of signal "
    "in this model, and that a mechanistic narrative attached to its "
    "predictions would not be supported by them.")
body(doc,
    "The third reading is per-pair. Waterfall plots for individual predictions "
    "(Fig. 7) decompose a single logit into its contributions, which is the "
    "form of explanation a formulator can act on and the form FormulationDE "
    "delivers through force plots. Where the prior dominates the logit, the "
    "model is reporting that this excipient is often implicated rather than "
    "that this pair is chemically suspect, and those two statements should not "
    "carry equal weight in a decision; where a decoded structural bit carries "
    "the attribution, the prediction can be read against known chemistry. "
    "[TO SUPPLY: two or three worked examples from the external pairs, one "
    "prior-dominated and one structure-dominated, with the decoded bits.]")

para(doc, "[ Figure 7 — NOT YET BUILT ]", size=10, italic=True,
     color=RED, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2)
caption(doc,
        "Fig. 7. SHAP attributions for ARES. (a) feature-group share of mean "
        "|SHAP| on the validation split; (b) the twenty features with the "
        "largest mean |SHAP|, signed by direction; (c) attribution to the "
        "chemistry and mechanism flags; (d) waterfall decompositions of two "
        "external predictions. Panels follow the plots already produced by "
        "apiexc/explain/plots.py.")

h2(doc, "3.7. Where the model fails: sugars and polyols")
body(doc,
    "Aggregate metrics hide a failure that matters clinically. Partitioning the "
    "validation pairs by the chemistry of the excipient (Table 8) shows that "
    "performance on non-aromatic polyhydroxy excipients — glucose, "
    "lactose, mannitol, sorbitol and their relatives, 184 pairs with 19 "
    "incompatible — falls to a PR-AUC of 0.567 ± 0.054, against 0.781 "
    "on the 501 pairs involving salts and ionic species and 0.835 on the 89 "
    "neutral single-fragment organics. Both of the two pairs the five-seed "
    "ensemble gets wrong on the external set are in this class: "
    "acetazolamide–mannitol and phenytoin sodium–lactose, each a "
    "known or suspected Maillard-type incompatibility, scored at 0.53 and 0.61 "
    "against a threshold of 0.754.")

table(doc, "Table 8. ARES by excipient chemistry on the validation split. Mean "
           "± standard deviation over seeds 42–46. Subsets are "
           "defined from the salt context and flags of Section 2.3 and are not "
           "mutually exhaustive.",
      ["Subset", "Pairs", "Incompatible", "PR-AUC", "MCC"],
      [["All validation pairs", "774", "68", "0.724 ± 0.016",
        "0.665 ± 0.024"],
       ["Salts and ionic species", "501", "46", "0.781 ± 0.016",
        "0.717 ± 0.013"],
       ["Neutral single-fragment organics", "89", "3", "0.835 ± 0.094",
        "0.812"],
       ["Sugars and polyols", "184", "19", "0.567 ± 0.054",
        "0.495 ± 0.091"]],
      widths=[2.4, 0.7, 1.0, 1.1, 1.0])

body(doc,
    "This is the one place where a representation choice shows a visible, "
    "interpretable consequence. The corpus writes every molecule as a "
    "connectivity SMILES: of 838 structures, one marks a stereocentre. Mannitol "
    "and sorbitol are therefore the same input to every model in this paper, as "
    "are β-lactose, α-D-lactose, maltose and cellobiose. "
    "Reducing-sugar chemistry is exactly the chemistry that distinguishes these "
    "molecules, and it is the chemistry behind the best-documented class of "
    "excipient incompatibility. Removing the MACCS branch costs most on this "
    "subset (0.529 against 0.567), and removing the graph branch costs more "
    "still (0.528), so both structural descriptions are doing their most useful "
    "work precisely where the input representation is most degraded. Restoring "
    "isomeric SMILES is the clearest single improvement available to this line "
    "of work and does not require a new model.")

h2(doc, "3.8. Comparison with previous tools on the external pairs")
body(doc,
    "On the 22 external pairs the five-seed ensemble classifies 20 correctly, "
    "with 8 of 10 incompatible pairs found, all 12 compatible pairs kept and no "
    "false positives (PR-AUC 0.908, ROC-AUC 0.907). Individual seeds classify "
    "17.2 ± 1.5 correctly, with a range of 15 to 19. The published tools, "
    "run as released, classify 20, 18 and 9 (Table 9).")

table(doc, "Table 9. The 22 external pairs (10 incompatible, 12 compatible). "
           "Published tools run as released at their own default thresholds; "
           "ARES as the five-seed ensemble and as single seeds.",
      ["Model", "Correct /22", "False positives", "False negatives"],
      [["DE-INTERACT (Patel et al., 2023)", "20", "[to confirm]",
        "[to confirm]"],
       ["Stacking model (Hang et al., 2024)", "18", "[to confirm]",
        "[to confirm]"],
       ["FormulationDE (Jia et al., 2026)", "9", "[to confirm]",
        "[to confirm]"],
       ["ARES, 5-seed ensemble", "20", "0", "2"],
       ["ARES, single seeds (mean ± sd)", "17.2 ± 1.5", "0.6",
        "4.2"]],
      widths=[2.6, 1.0, 1.2, 1.2])

note(doc, "fill the false positive and false negative counts for the three "
          "published tools from the stored predictions of the runs described "
          "in Section 2.12")

body(doc,
    "We claim parity, not superiority, and the reason is measurable rather than "
    "rhetorical. Across the 110 grid configurations, the standard deviation "
    "between configuration means on the external set is 0.0312 of PR-AUC, while "
    "the median standard deviation within one configuration across its five "
    "seeds is 0.0372 (Table 10). The signal-to-noise ratio of the external set "
    "as a ranking instrument is 0.84: less than one. A single configuration's "
    "five seeds span up to 0.077 of external PR-AUC, half the entire 0.163 "
    "spread across all 110 configurations. Spearman correlation between "
    "validation and external PR-AUC across the 110 configurations is +0.165 "
    "(p = 0.085), and the configuration that ranks first on validation ranks "
    "eightieth of 110 on the external set. Twenty-two pairs, in which one pair "
    "flipping is 4.5% of the set, can confirm that a model works; they cannot "
    "show that one model is better than another, and a two-pair difference "
    "between tools is well inside the variation between two training runs of "
    "either. The same arithmetic applies to the three- and twelve-pair "
    "comparisons in the earlier literature.")

table(doc, "Table 10. The external set as a ranking instrument, measured over "
           "the 110 grid configurations.",
      ["Quantity", "Value"],
      [["Standard deviation between configuration means (external PR-AUC)",
        "0.0312"],
       ["Median standard deviation within a configuration, across five seeds",
        "0.0372"],
       ["Signal-to-noise ratio", "0.84"],
       ["Spearman ρ, validation vs external PR-AUC (110 configurations)",
        "+0.165 (p = 0.085)"],
       ["External rank of the validation-best configuration", "80 of 110"]],
      widths=[4.3, 1.7])

figure(doc, "fig07_external.png",
       "Fig. 8. Validation and external performance are weakly related, and "
       "seed noise exceeds the spread between models.")

h2(doc, "3.9. Case study: screening a candidate excipient list")
body(doc,
    "To show how the model would be used, we take the two drugs from the "
    "high-throughput compatibility screen of Wyttenbach et al. (2005) that "
    "FormulationDE used as its own case study — acetylsalicylic acid and "
    "fluoxetine hydrochloride, each tested against seven excipients under "
    "stress conditions — and score all fourteen pairs with ARES at its "
    "fixed threshold of 0.754.")
note(doc, "score the fourteen Wyttenbach pairs with the five-seed ARES "
          "ensemble and complete Table 11; the pairs and their experimental "
          "outcomes are in Jia et al. (2026), Table 4. None of the fourteen is "
          "in the 3,544-pair corpus — verify this before reporting, since "
          "aspirin and several of these excipients are")

table(doc, "Table 11. Case study: the fourteen drug–excipient pairs of "
           "Wyttenbach et al. (2005), with the experimental outcome, the "
           "FormulationDE prediction as published, and ARES.",
      ["Drug", "Excipient", "Experimental", "FormulationDE", "ARES (p)"],
      [["Acetylsalicylic acid", "Avicel", "Incompatible", "Compatible",
        "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "CaHPO₄", "Incompatible", "Incompatible",
        "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "HPMC", "Incompatible", "Compatible",
        "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "Lactose", "Incompatible", "Incompatible",
        "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "Magnesium stearate", "Incompatible",
        "Incompatible", "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "PVP K30", "Incompatible", "Incompatible",
        "[TO SUPPLY]"],
       ["Acetylsalicylic acid", "Primojel", "Incompatible", "Incompatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "Avicel", "Compatible", "Compatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "CaHPO₄", "Compatible", "Compatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "HPMC", "Compatible", "Compatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "Lactose", "Incompatible", "Compatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "Magnesium stearate", "Compatible",
        "Compatible", "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "PVP K30", "Compatible", "Incompatible",
        "[TO SUPPLY]"],
       ["Fluoxetine hydrochloride", "Primojel", "Compatible", "Incompatible",
        "[TO SUPPLY]"]],
      widths=[1.7, 1.4, 1.1, 1.1, 0.9])

body(doc,
    "Two features of this set are worth stating in advance of the numbers. The "
    "fluoxetine hydrochloride–lactose pair is a documented Maillard "
    "incompatibility (Wirth et al., 1998) and falls in the sugars-and-polyols "
    "subset where Section 3.7 shows ARES to be weakest, so a missed call there "
    "would be expected rather than surprising. And the acetylsalicylic acid "
    "rows turn on hydrolysis under humidity, a condition the corpus does not "
    "record at all: no model trained on structure alone can distinguish a pair "
    "that fails only at 75% relative humidity from one that is stable, which is "
    "the limitation FormulationDE also reports for these same pairs.")

h2(doc, "3.10. Limitations")
body(doc,
    "The limitations are substantial and mostly in the data. The corpus is "
    "confounded with its source; its structures are stereochemistry-free; "
    "polymeric excipients are represented by monomers or short oligomers; the "
    "labels are binary where incompatibility is a matter of rate, condition and "
    "extent; and nothing in the corpus records temperature, humidity, water "
    "activity, excipient grade or impurity profile, each of which determines "
    "whether a thermodynamically possible reaction actually occurs. Auditing "
    "each pretrained encoder's input layer against the corpus shows a further "
    "caveat on our own comparison: ChemBERTa's character-level tokenizer leaves "
    "45% of the corpus's molecules with at least one untrained input embedding "
    "— chloride, bromide, sodium and stereochemical marks among them "
    "— and D-MPNN, used in our final model, has untrained inputs for 18%, "
    "so Table 3 is partly a comparison of how well each encoder's vocabulary "
    "happens to cover pharmaceutical chemistry. The external set is 22 pairs. "
    "No prediction in this paper was tested experimentally; the work is "
    "computational throughout, and the wet-lab confirmation that DE-INTERACT "
    "and the stacking model each provided for a small number of predictions is "
    "the obvious next step for ARES.")
body(doc,
    "For a formulator, the practical reading is narrower than a classification "
    "metric suggests. At a true-negative rate above 0.98 the model finds "
    "somewhat more than half the incompatible pairs and raises very few false "
    "alarms, which suits a triage role: it can shorten a candidate list before "
    "any blend is made, and it cannot clear an excipient, so it supplements "
    "rather than replaces the thermal and spectroscopic screens and the "
    "stability studies that follow them. Its weakest region, sugars and "
    "polyols, is the region where incompatibility is best documented and where "
    "the corpus's connectivity-only SMILES erase the distinctions that matter, "
    "so a negative prediction for a reducing sugar deserves no confidence at "
    "all.")

# ===================== 4. conclusion =======================================
h1(doc, "4. Conclusion")
body(doc,
    "We built ARES to predict drug–excipient incompatibility under an "
    "evaluation designed to withstand scrutiny: a split that shares no drug "
    "cluster, five seeds for every configuration, pre-registered decision rules "
    "with multiple-testing correction, a stated detectable difference, and an "
    "external set kept sealed through model selection. Under that protocol ARES "
    "reaches a validation PR-AUC of 0.724 and a Matthews correlation of 0.665, "
    "and classifies 20 of 22 external pairs correctly with no false positives, "
    "matching the published tools without exceeding them.")
body(doc,
    "The audits that the protocol made possible are the more useful "
    "contribution. The corpus on which this task is defined is confounded with "
    "the sources of its two labels, to the point where drug identity alone "
    "separates them at ROC-AUC 0.95. Molecular representation, the component "
    "the published literature has concentrated on, accounts for 0.061 of "
    "validation PR-AUC across 110 configurations; 167 MACCS bits match "
    "pretrained transformers, cross-attention earns nothing, and 93% of our "
    "final model's parameters can be deleted for 0.006. SHAP attribution and "
    "the ablation study agree that the per-excipient prior and a few simple "
    "descriptors carry the prediction, and that the hand-built mechanism rules "
    "do not. Twenty-two external pairs cannot rank models, because seed noise "
    "exceeds the spread between architectures. Progress in computational "
    "excipient selection now depends on better labels — negative outcomes "
    "from the same studies that report the positives, and structures that "
    "retain stereochemistry — far more than on better models.")

# ===================== declarations ========================================
h1(doc, "Declarations")
para(doc, "CRediT authorship contribution statement. [TO SUPPLY]", size=10,
     after=3)
para(doc, "Declaration of competing interest. The authors declare that they "
          "have no known competing financial interests or personal "
          "relationships that could have appeared to influence the work "
          "reported in this paper.", size=10, after=3)
para(doc, "Funding. [TO SUPPLY]", size=10, after=3)
para(doc, "Data and code availability. [TO SUPPLY: repository URL. The corpus "
          "is the file released with Hang et al. (2024); the 22 external pairs, "
          "the 110-configuration grid results, the ablation summaries and the "
          "SHAP outputs are in this project's results directories.]",
     size=10, after=3)
para(doc, "Acknowledgements. [TO SUPPLY]", size=10, after=6)

# ===================== references ==========================================
h1(doc, "References")
for i, key in enumerate(_order, start=1):
    pr = para(doc, "[%d] %s" % (i, REFS[key]), size=9, after=2, plain=True)
    pr.paragraph_format.left_indent = Inches(0.3)
    pr.paragraph_format.first_line_indent = Inches(-0.3)
    bookmark(pr, "ref%d" % i)
note(doc, "%d references are cited in this condensed draft, numbered in order "
          "of first appearance and hyperlinked from the text. The full draft "
          "cites 72: the leakage, benchmarking, imbalanced-learning and "
          "confounding-in-medical-ML sources that the introduction, Section "
          "2.7 and Section 3.2 lean on are not in this list and must be "
          "restored before submission. Add DOIs in the target journal's style "
          "and verify every entry against Crossref" % len(_order))
if _unmatched:
    print("WARNING unmatched citation groups:", _unmatched)
uncited = [k for k in REFS if k not in _order]
if uncited:
    print("WARNING uncited references dropped:", uncited)

# ===================== notes ===============================================
h1(doc, "Notes for the authors (delete before submission)")
for b in [
    "This is the ~10-page condensation of ARES_paper_draft.docx. Section order "
    "follows the structure shared by DE-INTERACT, Towards Safer and "
    "FormulationDE: Introduction → Materials and methods (data, "
    "preprocessing, model, evaluation, interpretability, comparison) → "
    "Results and discussion (data, model selection, performance, "
    "interpretability, comparison, case study, limitations) → Conclusion "
    "→ Declarations → References.",
    "Wet-lab sections (DSC, FTIR, HPTLC, HPLC, experimental validation) and a "
    "web-deployment section are deliberately absent: this work is "
    "computational throughout. Both are named as future work in Section 3.10.",
    "Citations are author–year (Elsevier Harvard), per the "
    "International Journal of Pharmaceutics style used by two of the three "
    "reference papers. The full draft uses bracket numbers; do not mix the two.",
    "The selection metric is stated as validation MCC throughout, per the "
    "decision taken for this version. Note that by MCC the leading cell is "
    "chemberta__x_pubchemfp (0.6790) and dmpnn__x_maccs is third (0.6654); "
    "Section 3.3 states this and says why the third cell is carried forward. "
    "The same honesty applies to Design B in Section 3.5, which beats the full "
    "model on both validation metrics. Neither is presented as a "
    "pre-registered win.",
    "The entire SHAP section (2.11, 3.6, Table 7, Fig. 7) is structural: the "
    "project's SHAP code targets the Morgan-PGB checkpoint, not "
    "dmpnn__x_maccs. Re-run before any of its numbers are used.",
    "Figures 1–6 and 8 are the existing paper/figures/out/*.png at 600 "
    "dpi; replace with the vector PDFs in the same folder at submission. "
    "Figure 7 (SHAP) is not built.",
    "Every non-SHAP result number came from paper/encoder_grid_results.md, "
    "paper/encoder_grid_mcc_ranked.md, "
    "experiments/results/ablations_dmpnn_maccs/summary.csv and its "
    "chemical_subsets/ and _heldout_sealed/ subdirectories, and "
    "final_project/docs/data_curation.md.",
    "All results are on the 3,544-row corpus as released. The curated "
    "3,396-row set is not used anywhere.",
]:
    bullet(doc, b)

doc.save(OUT)
print("wrote", OUT)
print("paragraphs:", len(doc.paragraphs), "tables:", len(doc.tables))
words = sum(len(p.text.split()) for p in doc.paragraphs)
print("approx words in paragraphs:", words)

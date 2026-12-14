"""Export chosen rise/fall examples (D246) as JS rows [field, name, flag, rank, of, counts from flag-2] plus the summary.
  python scripts/rf_export.py DIR"""
import json, sys
D = sys.argv[1]
PICK = [  # (field, side, exact concept name in the output, display name)
 ("ml", "rising", "large language models", "Large language models"), ("ml", "rising", "language model", "Language models"),
 ("ml", "rising", "pre-trained models", "Pre-trained models"), ("ml", "rising", "self-attention mechanism", "Self-attention"),
 ("ml", "rising", "reinforcement learning", "Reinforcement learning"), ("ml", "rising", "knowledge distillation", "Knowledge distillation"),
 ("ml", "rising", "explainable deep learning", "Explainable deep learning"),
 ("alz", "rising", "Gastrointestinal Microbiome", "Gut microbiome"), ("alz", "rising", "phosphorylated tau 181", "Phosphorylated tau 181 (p-tau181)"),
 ("alz", "rising", "Glial Fibrillary Acidic Protein", "Glial fibrillary acidic protein (GFAP)"), ("alz", "rising", "subjective cognitive decline", "Subjective cognitive decline"),
 ("alz", "rising", "Metabolomics", "Metabolomics"), ("alz", "rising", "Disease-modifying treatment", "Disease-modifying treatment"),
 ("br", "rising", "circulating tumor DNA", "Circulating tumour DNA"), ("br", "rising", "PD-L1 expression", "PD-L1 expression"),
 ("br", "rising", "long non-coding RNA", "Long non-coding RNA"), ("br", "rising", "abemaciclib", "Abemaciclib"),
 ("br", "rising", "tumor immune microenvironment", "Tumour immune microenvironment"), ("br", "rising", "immune cell infiltration", "Immune cell infiltration"),
 ("ph", "rising", "oral PrEP", "Oral PrEP"), ("ph", "rising", "pandemic preparedness", "Pandemic preparedness"), ("ph", "rising", "PrEP access", "PrEP access"),
 ("astro", "rising", "JWST", "JWST (James Webb Space Telescope)"), ("astro", "rising", "pulsar timing arrays", "Pulsar timing arrays"),
 ("astro", "rising", "axion-like particles", "Axion-like particles"), ("astro", "rising", "stochastic gravitational wave background", "Gravitational wave background"),
 ("astro", "rising", "cosmic dawn", "Cosmic dawn"), ("astro", "rising", "reheating", "Reheating"),
 ("br", "fading", "TWIST1", "TWIST1 (gene)"), ("br", "fading", "Epithelial Cell Adhesion Molecule", "EpCAM (cell adhesion molecule)"),
 ("br", "fading", "MammaPrint", "MammaPrint (gene test)"),
 ("alz", "fading", "nicotinic acetylcholine receptors", "Nicotinic acetylcholine receptors"), ("alz", "fading", "Han Chinese population", "Han Chinese population"),
 ("ph", "fading", "antimicrobial resistance surveillance", "Antimicrobial resistance surveillance"),
 ("ph", "fading", "Translational Research, Biomedical", "Translational research"),
 ("astro", "fading", "swampland conjectures", "Swampland conjectures"),
 ("ml", "fading", "gibbs sampler", "Gibbs sampler"),
]
O = {f: json.load(open(f"{D}/{f}.json")) for f in ("br", "alz", "ph", "astro", "ml")}
for f, o in O.items():
    s = o["summary_2017_2019"]
    print(f"SUM {f} " + json.dumps({m: s[m] for m in ("history", "history+context")}) + " base " + json.dumps(s["base"]))
for f, side, nm, disp in PICK:
    hit = [c for c in O[f][side] if c["concept"] == nm]
    if not hit:
        print(f"MISSING {f} {side} {nm}")
        continue
    c = hit[0]
    cs = [c["counts"][str(y)] for y in range(c["flag_year"] - 2, 2026) if str(y) in c["counts"]]
    print(f'ROW {side} ["{f}", "{disp}", {c["flag_year"]}, {c["rank"]}, {c["of"]}, {json.dumps(cs)}]')

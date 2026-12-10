"""Step 14 - build the project report PDF (reports/Flickr_Focal_Length_Report.pdf).

The report is organised as a story around one question (can a photo tell you what lens took it?): each chapter
asks one question, answers it, shows one main chart, gives the evidence and states its caveat. Long tables,
settings and commands are in the appendices.

Numbers come from the project's result files (reports/*.csv / *.json; counts from facts.json, validation
tests from review_tests.json, group tests from focal_step_comparison.json), so re-running after new results keeps
the report consistent. The few numbers written as text (chapter 6) describe the review of 2 December 2026.
Charts: reports/figures/eda_* (06_eda.py) and report_* (report_charts.py); demo_screenshot.png is a screenshot of demo/app.py.

Run:  python scripts/16_collect_facts.py && python scripts/report_charts.py && python scripts/14_build_report.py
"""
import json
from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, NextPageTemplate,
                                PageBreak, PageTemplate, Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

from flickrfocal import paths

R, F = paths.REPORTS, paths.FIGURES
OUT = R / "Flickr_Focal_Length_Report.pdf"
TITLE = "Focal Length by Image Type"

# ------------------------------------------------------------------ fonts & styles
FONT_DIR = Path("C:/Windows/Fonts")
if (FONT_DIR / "segoeui.ttf").exists():
    for name, f in [("UI", "segoeui.ttf"), ("UI-B", "segoeuib.ttf"), ("UI-I", "segoeuii.ttf"), ("UI-BI", "segoeuiz.ttf")]:
        pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f)))
    pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-BI")
    REG, BOLD = "UI", "UI-B"
else:
    REG, BOLD = "Helvetica", "Helvetica-Bold"

INK, INK2, MUTED = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#898781")
ACCENT, RULE = colors.HexColor("#2a78d6"), colors.HexColor("#e1e0d9")
SAND, SAND_RULE = colors.HexColor("#f8f1e2"), colors.HexColor("#c98500")
TINT, HEAD_BG, ZEBRA = colors.HexColor("#eef4fc"), colors.HexColor("#efeee9"), colors.HexColor("#f8f8f6")

S = {
    "body": ParagraphStyle("body", fontName=REG, fontSize=9.6, leading=14, textColor=INK, spaceAfter=6, allowWidows=0, allowOrphans=0),
    "h1": ParagraphStyle("h1", fontName=BOLD, fontSize=17, leading=22, textColor=INK, spaceBefore=2, spaceAfter=10, keepWithNext=1),
    "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=12.5, leading=16, textColor=INK, spaceBefore=10, spaceAfter=5, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName=BOLD, fontSize=10.3, leading=14, textColor=INK, spaceBefore=7, spaceAfter=3, keepWithNext=1),
    "bullet": ParagraphStyle("bullet", fontName=REG, fontSize=9.6, leading=13.6, textColor=INK, leftIndent=13,
                             bulletIndent=3, spaceAfter=3),
    "caption": ParagraphStyle("caption", fontName=REG, fontSize=8.2, leading=11, textColor=INK2, spaceBefore=3,
                              spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName=REG, fontSize=8.1, leading=10.4, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=8.1, leading=10.4, textColor=INK),
    "callout": ParagraphStyle("callout", fontName=REG, fontSize=9.4, leading=13.4, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName=BOLD, fontSize=10, leading=13.4, leftIndent=0, spaceBefore=2),
    "toc2": ParagraphStyle("toc2", fontName=REG, fontSize=8.9, leading=11.6, leftIndent=14, textColor=INK2),
    "cover_t": ParagraphStyle("cover_t", fontName=BOLD, fontSize=30, leading=36, textColor=INK),
    "cover_s": ParagraphStyle("cover_s", fontName=REG, fontSize=13.5, leading=19, textColor=INK2),
    "stat_n": ParagraphStyle("stat_n", fontName=BOLD, fontSize=20, leading=24, textColor=ACCENT),
    "stat_l": ParagraphStyle("stat_l", fontName=REG, fontSize=8.6, leading=11.5, textColor=INK2),
}
PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
FRAME_W = PAGE_W - 2 * MARGIN


# ------------------------------------------------------------------ document
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(str(fn), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                         bottomMargin=MARGIN + 4, title=TITLE, author="Flickr focal-length project",
                         subject="Image-type classification, focal-length EDA and prediction on Flickr photos")
        frame = Frame(MARGIN, MARGIN + 4, FRAME_W, PAGE_H - 2 * MARGIN - 4, id="f", leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("cover", [frame], onPage=lambda c, d: None),
                               PageTemplate("body", [frame], onPage=self._decorate)])
        self._n = 0

    def beforeDocument(self):
        self._n = 0  # multiBuild lays out the document several times; keep bookmark keys identical each pass

    def _decorate(self, c, d):
        c.saveState()
        c.setStrokeColor(RULE)
        c.setLineWidth(0.6)
        c.line(MARGIN, MARGIN - 2, PAGE_W - MARGIN, MARGIN - 2)
        c.setFont(REG, 7.8)
        c.setFillColor(MUTED)
        c.drawString(MARGIN, MARGIN - 12, f"{TITLE} - project report")
        c.drawRightString(PAGE_W - MARGIN, MARGIN - 12, f"Page {d.page}")
        c.restoreState()

    def afterFlowable(self, f):
        level = getattr(f, "_toc", None)
        if level is not None:
            self._n += 1
            key = f"sec{self._n}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(f.getPlainText(), key, level=level, closed=level > 0)
            self.notify("TOCEntry", (level, f.getPlainText(), self.page, key))


story = []


def H(text, level=0):
    p = Paragraph(text, S["h1" if level == 0 else "h2" if level == 1 else "h3"])
    if level <= 1:
        p._toc = level
    story.append(p)


def P(text):
    story.append(Paragraph(text, S["body"]))


def B(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="\u2022"))


def callout(text, title=None):
    body = (f"<b>{title}</b><br/>" if title else "") + text
    t = Table([[Paragraph(body, S["callout"])]], colWidths=[FRAME_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), TINT), ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    story.extend([t, Spacer(1, 8)])


_fig_n = [0]


def fig(name, caption, width=FRAME_W, max_h=None):
    """Figures number themselves, in reading order."""
    _fig_n[0] += 1
    path = F / name
    w, h = PILImage.open(path).size
    dw, dh = width, width * h / w
    if max_h and dh > max_h:
        dh, dw = max_h, max_h * w / h
    story.append(KeepTogether([Image(str(path), width=dw, height=dh),
                               Paragraph(f"Figure {_fig_n[0]}. {caption}", S["caption"])]))


def _box(text, bg, rule):
    t = Table([[Paragraph(text, S["callout"])]], colWidths=[FRAME_W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, rule),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def qa(question, answer):
    """Opens every chapter: its question and its one-sentence answer."""
    story.extend([_box(f"<b>Question.</b> {question}<br/><b>Answer.</b> {answer}", TINT, ACCENT), Spacer(1, 8)])


def caveat(text):
    """Closes every chapter: what could make its answer wrong."""
    story.extend([Spacer(1, 3), KeepTogether([_box(f"<b>Caveat.</b> {text}", SAND, SAND_RULE)]), Spacer(1, 8)])


def tbl(rows, widths, bold_first_col=False, highlight_rows=(), font=None):
    """rows[0] is the header. Cells may be strings (wrapped in Paragraphs) or numbers."""
    cell, cellb = S["cell"], S["cellb"]
    if font:
        cell = ParagraphStyle("c2", parent=cell, fontSize=font, leading=font * 1.28)
        cellb = ParagraphStyle("c2b", parent=cellb, fontSize=font, leading=font * 1.28)
    data = []
    for i, r in enumerate(rows):
        data.append([Paragraph(str(c), cellb if (i == 0 or i in highlight_rows or (bold_first_col and j == 0))
                               else cell) for j, c in enumerate(r)])
    total = sum(widths)
    t = Table(data, colWidths=[FRAME_W * w / total for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTED),
          ("LINEBELOW", (0, -1), (-1, -1), 0.6, RULE), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("TOPPADDING", (0, 0), (-1, -1), 3.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    for i in range(1, len(rows)):
        if i % 2 == 0:
            st.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
    for i in highlight_rows:
        st.append(("BACKGROUND", (0, i), (-1, i), TINT))
    t.setStyle(TableStyle(st))
    story.extend([KeepTogether([t]) if len(rows) <= 14 else t, Spacer(1, 9)])


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


# ------------------------------------------------------------------ results we read
def load(name):
    return json.loads((R / name).read_text())


FX = load("facts.json")
BM = load("focal_benchmark.json")
bench = BM["clean_test_photos"]          # fair to every model version (12_focal_benchmark.py)
teacher = load("teacher_metrics.json")
typem = load("type_metrics.json")
fC = load("focal_dino_metrics.json")
cal = load("focal_dino_calibration.json")
mc = load("method_comparison.json")
lc = load("teacher_learning_curve.json")
pop = pd.read_csv(R / "eda_population_buckets_by_camera.csv")
summ = pd.read_csv(R / "eda_type_summary.csv")
excl = pd.read_csv(R / "eda_phone_exclusions.csv", index_col=0)
rob = pd.read_csv(R / "eda_robustness_gold_vs_pseudo.csv")
top = pd.read_csv(R / "eda_population_ilc_top_focals.csv")
tbuck = pd.read_csv(R / "eda_type_buckets_by_camera.csv")
btype = pd.read_csv(R / "eda_ilc_bucket_types.csv")
ycam = pd.read_csv(R / "eda_year_camera_mix.csv").set_index("year")
BK = ["ultra-wide", "wide", "standard", "short tele", "telephoto", "super-tele"]
BKL = ["Ultra-wide<br/>under 24", "Wide<br/>24-34", "Standard<br/>35-69", "Short tele<br/>70-134",
       "Telephoto<br/>135-299", "Super-tele<br/>300+"]
CAM = {"ilc": "Interchangeable-lens", "compact": "Compact / bridge", "phone": "Smartphone"}
CONST, TONLY = "Constant: always the training median", "Type only: the median of the predicted type"
V0, VA1, VA, VB, VC = ("Original: ConvNeXt-T 224, one number", "Phase A: range output, ConvNeXt-T 224",
                       "Phase A: range output, ConvNeXt-S 384", "Phase B: ConvNeXt-S 384, 3.5x more photos",
                       "Phase C: DINOv2 ViT-B, corrected labels")
VC0 = "Phase C first step: DINOv2 ViT-B at 224 px"
b0, bA1, bA, bB, bC = (bench[k] for k in (V0, VA1, VA, VB, VC))
RB = BM["range_baselines"]
GS = typem["gold_scores"]
tm_, tt_, tc_ = GS["model"], GS["teacher"], GS["clip_zero_shot"]
TYPE_NET = "DINOv2 ViT-B" if "dinov2" in typem["config"]["arch"] else "ConvNeXt-Tiny"
PX = fC["config"]["img_size"]
ilc = summ[summ.camera_type.eq("ilc")].set_index("type_label")
med = lambda ty: ilc.loc[ty, "median_mm"]  # noqa: E731
iqr = lambda ty: ilc.loc[ty, "IQR_mm"]  # noqa: E731


def ish(ty, b, cam="ilc"):
    """Share of one type's photos in one focal range."""
    s = tbuck[tbuck.camera_type.eq(cam) & tbuck.type_label.eq(ty) & tbuck.focal_bucket_name.eq(b)]
    return float(s["share"].iloc[0])


def bty(b, ty):
    s = btype[btype.focal_bucket_name.eq(b) & btype.type_label.eq(ty)]
    return float(s["share"].iloc[0])


def popsh(cam, b):
    s = pop[pop.camera_type.eq(cam) & pop.focal_bucket_name.eq(b)]
    return float(s["share"].iloc[0])


def civ(v, d=1):
    return f"{v[0]:.{d}f}-{v[1]:.{d}f}%"


def cip(v, d=0):
    return f"{v[0] * 100:.{d}f}-{v[1] * 100:.{d}f}%"


ysh = ycam.div(ycam.sum(axis=1), axis=0)
cross = int(next(y for y in ysh.index if y > 2003 and ysh.loc[y, "ilc"] > ysh.loc[y, "compact"]))
ph_recent = ysh.loc[2018:, "phone"]
phone_wide = popsh("phone", "wide")
N_TEST = bench[CONST]["n"]
src = FX["f35_by_source"]
RV = load("review_tests.json")
OV = load("focal_dino_overfitting.json")
SC = load("focal_step_comparison.json")             # 18_compare_steps.py
LA = load("label_agreement.json")                   # 20_label_agreement.py: blind second pass over 100 hand labels
OC = load("open_model_comparison.json")             # 21_compare_open_model.py: the shareable copy (5.5)
BC = load("browser_model_check.json")               # 22_publish_hf.py --check: its 8-bit copy for browsers (5.5)
SPACE, MODEL_PAGE = "https://huggingface.co/spaces/saschabk/flickr-focal-length", "https://huggingface.co/saschabk/flickr-focal-length"


def link(url, text):
    return f'<a href="{url}" color="#2a78d6">{text}</a>'

OM, OO, OD, BT = OC["main"], OC["open"], OC["open_minus_main"], OC["by_true_range"]
la_changed = sum(c["n"] for c in LA["changed"])
la_mix = sum(c["n"] for c in LA["changed"] if "mix" in (c["first"], c["second"]))
la_mp = sum(c["n"] for c in LA["changed"] if {c["first"], c["second"]} == {"mix", "portrait"})
GT = {g["group"]: g for g in SC["test"]["groups"]}  # 224 px against 392 px, test photos
GV = {g["group"]: g for g in SC["val"]["groups"]}   # the same on validation photos
TO, TL = SC["type_only"], SC["type_by_lens"]
ex, im, gd = FX["embedded_exif_check"], FX["impossible_dates"], FX["gold"]
sf, sc_ = FX["type_share_final"], FX["type_share_clip"]
tt = mc["type"]
fr, cn = tt["CLIP zero-shot, framing prompts (original)"], tt["CLIP zero-shot, content-only prompts"]
lcv = list(lc.values())
fz, best_fz = mc["focal"], mc["best_frozen_model"]
lin = fz["Frozen features, linear: CLIP + DINOv2"]
pl = {p["key"]: p for p in RV["pilots"]}
hrs = RV["train_hours"]
dmt, dmc = typem["model_minus_teacher_weighted_accuracy"], typem["model_minus_clip_zero_shot_weighted_accuracy"]
pb, pz, p0 = (BM["final_vs_others"][k] for k in (VB, VC0, V0))
ct = cal["val"]["median_error_pct_by_confidence_third"]
by_r, bias = bC["median_error_pct_by_true_range"], bC["bias_by_true_range_pct"]


def pts(v, d=1):
    return f"{v:+.{d}f}"


def ptci(v, d=1):
    return f"{v[0]:+.{d}f} to {v[1]:+.{d}f}"


# ================================================================== COVER
story.append(Spacer(1, 48 * mm))
story.append(Paragraph(TITLE, S["cover_t"]))
story.append(Spacer(1, 4 * mm))
story.append(Paragraph(f"Can a photo tell you what lens took it? What the camera data of {FX['with_f35']:,} Flickr photos says about the focal lengths "
                       "people use for portraits, landscapes and everything else, and how far a model can read the focal length from the "
                       "pixels", S["cover_s"]))
story.append(Spacer(1, 10 * mm))
stats = [(f"{FX['downloaded']:,}", f"Flickr photos analysed<br/>({FX['with_f35']:,} with a 35mm-equivalent<br/>focal length in the metadata)"),
         (f"{tm_['weighted_accuracy']:.0%}", "image-type accuracy on held-out<br/>hand labels (population-weighted)"),
         (f"{bC['median_error_pct']:.1f}%", "typical focal-length error<br/>(median, 35mm-equivalent)"),
         (f"{FX['gold']['usable']:,}", "photos hand-labeled to define<br/>and check the image types")]
cells = [[Paragraph(n, S["stat_n"]) for n, _ in stats], [Paragraph(l, S["stat_l"]) for _, l in stats]]
st = Table(cells, colWidths=[FRAME_W / 4] * 4)
st.setStyle(TableStyle([("LINEABOVE", (0, 0), (-1, 0), 2, ACCENT), ("TOPPADDING", (0, 0), (-1, 0), 8),
                        ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                        ("VALIGN", (0, 0), (-1, -1), "TOP")]))
story.append(st)
story.append(Spacer(1, 16 * mm))
story.append(Paragraph("Project report - 10 December 2026 edition: adds a blind second labeling pass (3.5) and a shareable copy of the model with an "
                       "online demo (5.5). The main models and results are unchanged since 2 December; the report was reorganised around one question "
                       "on 3 December (6.3)<br/>"
                       "Data: FlickrExif (Ramos et al., ICCV 2025), Creative Commons-licensed Flickr photos, "
                       "2000-2025", S["stat_l"]))
story.append(NextPageTemplate("body"))
story.append(PageBreak())

# ================================================================== CONTENTS
story.append(Paragraph("Contents", ParagraphStyle("toch", parent=S["h1"], keepWithNext=0)))
toc = TableOfContents()
toc.levelStyles = [S["toc1"], S["toc2"]]
toc.dotsMinLevel = 0
toc.tableStyle = TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                             ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)])
story.append(toc)
story.append(PageBreak())

# ================================================================== SUMMARY (one page)
H("Summary")
P("<b>Can a photo tell you what lens took it?</b> Largely yes, but the answer is in the pixels, not in the subject. Knowing that a "
  f"photo is a portrait or a landscape barely helps. A model that looks at the picture names the right focal range (one of six) for "
  f"<b>{bC['range_accuracy']:.0%}</b> of photos, with a typical error of <b>{bC['median_error_pct']:.1f}%</b> (95% interval "
  f"{civ(bC['median_error_pct_ci'])}), and it can say when it is unsure. 'Lens' here means the focal length in "
  "35mm-equivalent millimetres: the data does not record which lens was used.")
tbl([["Chapter", "Question", "Answer"],
     ["1. What photographers do", "Does the subject decide the lens?",
      f"Only loosely. Interchangeable-lens portraits have a median of {med('portrait'):.0f} mm and landscapes {med('landscape'):.0f} mm, but their middle "
      f"halves overlap ({iqr('portrait')} and {iqr('landscape')} mm)."],
     ["2. The turning point", "Is the type enough to guess?",
      f"No. Naming the most common range of the photo's type is right {TO['all']['type_only']:.0%} of the time, against {TO['all']['majority']:.0%} for always "
      "naming the most common range of all."],
     ["3. Teaching the type", "Can a model learn my definitions of portrait, landscape and mix?",
      f"Yes. CLIP, off the shelf, matches my held-out labels {tc_['weighted_accuracy']:.0%} of the time; the classifier trained on my labels {tt_['weighted_accuracy']:.0%}; "
      f"my own image model {tm_['weighted_accuracy']:.0%}. CLIP was weakest on wide-angle photos ({TL['clip']['wide']:.0%} right under 35 mm)."],
     ["4. Reading the pixels", "Can a model see focal length?",
      f"Yes. Typical error fell from {b0['median_error_pct']:.1f}% (first version) to {bC['median_error_pct']:.1f}%; always guessing the median gives {bench[CONST]['median_error_pct']:.0f}%."],
     ["5. When to believe it", "How far can you trust one answer?",
      f"The model's own confidence is a good guide: {bC['median_error_pct_confident_half']:.1f}% typical error on its confident half of photos, {bC['median_error_pct_unsure_half']:.1f}% on the rest. "
      f"Super-telephoto is the weak spot ({by_r['super-tele']:.0f}%). A copy trained only on shareable photos runs an online demo "
      f"({OO['median_error_pct']:.1f}% typical error)."],
     ["6. What went wrong", "What did checking the work change?",
      "Mislabelled cameras, people with several accounts and cropped photos were found and fixed, and some earlier claims did not survive retesting."]],
    [1.7, 2.0, 5.0], bold_first_col=True, font=8.2)
H("What it means", 2)
B(["<b>The rules of thumb hold on average, not photo by photo.</b> Portraits do lean longer than landscapes, yet "
   f"{ish('portrait', 'wide') + ish('portrait', 'ultra-wide'):.0%} of interchangeable-lens portraits are shot wider than 35 mm.",
   "<b>The picture carries far more than the subject does.</b> The gap between guessing from the type and reading the pixels is "
   f"{100 * (TO['all']['final'] - TO['all']['type_only']):.0f} points of right range.",
   "<b>Some photos cannot reveal their focal length.</b> A flat subject (a sign, a mural, bark) looks the same at any focal length. When the "
   "picture gives little to go on, the model gives a wide range and says it is unsure."])
callout("Read chapters 1 and 2 for the photography, 3 and 4 for the models, 5 before you rely on any single prediction, and 6 for what was wrong "
        "along the way. Every chapter opens with its question and answer and closes with its caveat. Long tables, settings, commands and the glossary "
        "are in the appendices.", "How to use this report")
story.append(PageBreak())

# ================================================================== 1. WHAT PHOTOGRAPHERS DO
H("1. What photographers do")
qa("Does the subject decide the lens?",
   f"Only loosely. Among interchangeable-lens cameras, portraits have a median of {med('portrait'):.0f} mm, landscapes {med('landscape'):.0f} mm, mixes "
   f"{med('mix'):.0f} mm and other subjects {med('other'):.0f} mm, but the types overlap heavily.")
fig("report_type_ranges.png",
    "Median (dot) and middle 50% (bar) of focal length for each camera type and image type. The bars of different types overlap "
    "heavily, and within compacts and phones the types barely differ.", max_h=118 * mm)
P("Before any model, the data itself answers much of this. The chapter goes from the broadest view (all photos, by camera type and year) to the "
  "narrowest (focal length per image type), and ends with how far the type-based numbers can be trusted.")

H("1.1 The data", 1)
P("FlickrExif (Ramos et al., ICCV 2025) was collected through the Flickr API by sampling 2,000-4,000 safe-for-work, "
  "permissively licensed photos every month from January 2000 to August 2025, with at most 10 photos per "
  "photographer per month. That design matters later: every month weighs roughly the same, so the 2000s "
  "compact-camera era counts as much as the smartphone era. Each row carries the camera make and model, "
  "exposure, aperture, ISO and focal length. The images themselves are fetched from Flickr.")
tbl([["Item", "Count", "Note"],
     ["Photos in FlickrExif", f"{FX['rows']:,}", f"{FX['accounts']:,} Flickr accounts"],
     ["... with a focal length in their camera data", f"{FX['with_focal']:,}", ""],
     ["... with a 35mm-equivalent focal length", f"{FX['with_f35']:,}", f"{FX['f35_share']:.1%} of those with a focal length (1.2)"],
     ["... with a capture-year label", f"{FX['year_rows']:,}", f"the authors' balanced Year subset: {FX['year_per_year']:,} per year, 2000-2024"],
     ["Images downloaded and analysed", f"{FX['downloaded']:,}", f"{FX['download_fail_share']:.1%} of {FX['download_attempts']:,} attempts had been deleted or were unavailable"],
     ["Images with an image-type label", f"{FX['downloaded']:,}", f"{FX['gold']['usable']:,} by hand, the rest by the teacher classifier (chapter 3)"]],
    [3.2, 1.2, 4.2])

H("1.2 The unit: 35mm-equivalent focal length", 1)
P("Camera data records the <i>physical</i> focal length, which means different things on different cameras: "
  "4.2 mm on an iPhone and 26 mm on a full-frame camera show the same field of view. Comparing them requires "
  "the <b>35mm-equivalent</b>: physical focal length times the sensor's crop factor. It is also the only thing "
  "the pixels can reveal, so it is the unit used everywhere in this report. Where each camera's crop factor comes from is in "
  "appendix B.2.")
P(f"<b>How accurate is the conversion?</b> {ex['n']} downloaded files still contain a 35mm value written by the camera "
  f"itself. Compared with those, half the conversions are exact, {ex['within_5pct']:.0%} are within 5% and "
  f"{ex['within_10pct']:.0%} within 10%. That is {ex['by_camera']['ilc']['within_10pct']:.0%} for interchangeable-lens cameras "
  f"({ex['by_camera']['ilc']['n']} photos) but only {ex['by_camera']['phone']['within_10pct']:.0%} for phones "
  f"({ex['by_camera']['phone']['n']}), probably because <b>digital zoom is invisible</b> in FlickrExif's data. The sample is tiny "
  "and not random, so treat it as a sanity check.")

H("1.3 What the image types mean", 1)
P("The types describe the photographic genre, not the frame's orientation, and are defined by <b>subject and "
  "intent only</b>. They deliberately ignore framing, crop, background blur and how wide the view looks: "
  "those are exactly what a lens changes, so defining types by them would make the focal-length results "
  "circular (portraits would look telephoto by definition).")
tbl([["Type", "Definition", "Examples"],
     ["Portrait", "People are the reason the photo was taken; any scenery is incidental",
      "Headshots, selfies, group portraits, candid photos of particular people"],
     ["Landscape", "The place itself is the subject; people are absent or incidental",
      "Mountains, sea, countryside, cityscapes and skylines"],
     ["Mix", "Both the people and the place are deliberately the subject",
      "A hiker on a summit, someone posing at a landmark, a family at the beach as a travel memory"],
     ["Other", "Everything else", "Animals and birds, food, plants, objects, buildings, interiors, vehicles, "
                                  "events, sport, concerts, documents"]],
    [1.0, 3.2, 3.6], bold_first_col=True)
P("How every photo got its type label is the subject of chapter 3.")

H("1.4 Three camera worlds", 1)
P("Split by camera type, the focal-length mix looks completely different. Smartphones are effectively one lens: "
  f"{phone_wide:.0%} of phone photos are 24-34 mm (partly by assumption: see appendix B.2). Compacts cluster in the standard range ({popsh('compact', 'standard'):.0%} at 35-69 mm), "
  "reflecting their modest zooms. Interchangeable-lens cameras (DSLRs and mirrorless) spread across every range, with "
  f"{popsh('ilc', 'short tele'):.0%} at short telephoto and {popsh('ilc', 'super-tele'):.0%} at 300 mm or longer. This is why the rest of the "
  "chapter treats <b>interchangeable-lens cameras as the headline</b>: they are where the photographer actually chooses a "
  "focal length.")
fig("eda_population_buckets_by_camera.png",
    f"Share of photos in each 35mm-equivalent focal range, by camera type (all {FX['with_f35']:,} photos with a "
    "resolved focal length).")
rows = [["Camera type", "Photos"] + BKL]
for c in ("ilc", "compact", "phone"):
    s = pop[pop.camera_type.eq(c)].set_index("focal_bucket_name").reindex(BK)
    rows.append([CAM[c], f"{int(s['n'].iloc[0]):,}"] + [pct(v) for v in s["share"]])
tbl(rows, [2.3, 1.1] + [1] * 6)

H("1.5 Which focal lengths interchangeable-lens shooters use", 1)
t6 = ", ".join(f"{r.f35_mm:.0f} mm ({r.share_pct:.1f}%)" for r in top.head(8).itertuples())
P(f"The distribution is lumpy. The most common 35mm-equivalent values are {t6}. Several of these are the ends of popular zoom "
  "lenses (24-70, 70-200, and kit zooms of 18-55 mm, which appear as about 27-29 and 82-88 mm on crop sensors). FlickrExif "
  "has no lens model, so a prime lens and a zoom parked at its end cannot be told apart. <b>Read ranges and "
  "distributions, not single peaks.</b>")
fig("eda_population_ilc_hist.png",
    "Interchangeable-lens cameras: distribution of 35mm-equivalent focal length (log scale).", max_h=72 * mm)

H("1.6 How it changed over time", 1)
P("Using the authors' balanced Year subset (the same number of photos for every year), the camera mix shifts "
  f"dramatically. Compacts made up {ysh.loc[2004, 'compact']:.0%} of photos in 2004, interchangeable-lens cameras overtook them in "
  f"{cross}, and smartphones grew to {ph_recent.min():.0%}-{ph_recent.max():.0%} of photos from 2018 on. "
  "Interchangeable-lens shooters' focal-length mix changed comparatively little.")
callout(f"Years come from each camera's own clock, and many early ones are wrong. Of the {im['ilc_2000_of']:,} interchangeable-lens "
        f"photos dated 2000, <b>{im['ilc_2000']:,}</b> were taken with cameras released later (mostly the Nikon D90 of 2008): their clocks "
        f"were never set. {im['total']:,} photos dated before their camera's release were removed from these charts; wrong dates that are "
        "merely possible cannot be detected. Read trends from about 2004 on.", "Watch out: wrong clocks")
fig("eda_year_camera_mix.png", "Camera type of Flickr photos, by year (balanced Year subset).", max_h=68 * mm)
fig("eda_year_ilc_buckets.png", "Interchangeable-lens cameras: focal-length range by year.", max_h=68 * mm)

H("1.7 How common each image type is", 1)
P(f"By the final labels, about {sf['portrait']:.0%} of photos are "
  f"portraits, {sf['landscape']:.0%} landscapes, {sf['mix']:.0%} mixes and {sf['other']:.0%} other subjects (animals, food, objects, "
  f"buildings, events). CLIP's automatic labels had put landscapes at only {sc_['landscape']:.0%} and mixes at {sc_['mix']:.0%}, which is "
  "the first sign that they did not match my definitions (3.1).")

H("1.8 Focal length by image type", 1)
P("The core of the chapter. Among interchangeable-lens cameras:")
B([f"<b>Portraits</b> (n={int(ilc.loc['portrait', 'n']):,}) centre on the standard and short-telephoto ranges: "
   f"{ish('portrait', 'standard'):.0%} at 35-69 mm and {ish('portrait', 'short tele'):.0%} at 70-134 mm, median {med('portrait'):.0f} mm. "
   f"Still, {ish('portrait', 'wide'):.0%} are shot at 24-34 mm.",
   f"<b>Landscapes</b> (n={int(ilc.loc['landscape', 'n']):,}) lean wide: {ish('landscape', 'wide'):.0%} at 24-34 mm and "
   f"{ish('landscape', 'ultra-wide'):.0%} ultra-wide, median {med('landscape'):.0f} mm. But {ish('landscape', 'short tele'):.0%} use short "
   "telephoto, picking out distant scenery.",
   f"<b>Mixes</b> (n={int(ilc.loc['mix', 'n']):,}), people and place together, look like landscapes: {ish('mix', 'wide'):.0%} at 24-34 mm, "
   f"median {med('mix'):.0f} mm.",
   f"<b>Other</b> (n={int(ilc.loc['other', 'n']):,}) is the long-lens type: {ish('other', 'super-tele'):.0%} at 300 mm or more (wildlife, "
   f"birds, sports), median {med('other'):.0f} mm."])
cmpm = summ[summ.camera_type.eq("compact")]["median_mm"]
fig("eda_type_buckets_by_camera.png",
    "Focal-length range by image type, for each camera type. Within compacts the types barely "
    f"differ (medians {cmpm.min():.0f}-{cmpm.max():.0f} mm), and phones' median is 26 mm for every type.", max_h=215 * mm)
fig("report_ilc_ci_dots.png",
    "The same interchangeable-lens shares with 95% confidence intervals (photographers resampled). "
    "Intervals that do not overlap mark differences that sampling alone is unlikely to explain. They do not cover "
    "labelling mistakes (1.10).")
rows = [["Camera", "Type", "Photos", "Median", "Middle 50%", "Most common range", "Most common values"]]
for c in ("ilc", "compact", "phone"):
    for _, r in summ[summ.camera_type.eq(c)].iterrows():
        rows.append([CAM[c], r.type_label.capitalize(), f"{int(r.n):,}", f"{r.median_mm:.0f} mm",
                     f"{r.IQR_mm} mm", r.most_common_range, f"{r.top_focal_lengths_mm} (mm, share)"])
tbl(rows, [1.6, 0.9, 0.8, 0.8, 0.9, 1.4, 2.4], font=7.6)
fig("eda_ilc_type_distributions.png",
    "Interchangeable-lens cameras: full focal-length distribution of each type.", max_h=120 * mm)

H("1.9 The reverse view: what each focal range is used for", 1)
P("Turning the question around shows each range's job. On interchangeable-lens cameras, landscapes are the largest "
  f"group among ultra-wide photos ({bty('ultra-wide', 'landscape'):.0%}); portraits are the largest among standard "
  f"({bty('standard', 'portrait'):.0%}) and short-telephoto photos ({bty('short tele', 'portrait'):.0%}); and "
  f"{bty('super-tele', 'other'):.0%} of photos at 300 mm or longer are 'other' (wildlife and sport).")
fig("eda_ilc_bucket_types.png", "Interchangeable-lens cameras: image-type mix within each focal range.",
    max_h=80 * mm)

H("1.10 How far the type-based numbers can be trusted", 1)
P("Two checks guard against the labels themselves distorting the answer.")
P("<b>Hand labels versus machine labels.</b> If the classifier's labels were biased, hand-labeled photos of a "
  "type would show a different focal mix from machine-labeled ones. For interchangeable-lens portraits and landscapes the "
  "shares are close; the machine shares fall inside, or near the edge of, the hand labels' wide confidence intervals. With "
  "only a few hundred hand-labeled photos per type this check can rule out large distortions, not small ones.")
rows = [["Type", "Labels", "Photos"] + BKL]
for ty in ("portrait", "landscape"):
    for srcn, name in (("gold", "my hand labels"), ("teacher", "teacher classifier")):
        s = rob[rob.camera_type.eq("ilc") & rob.type_label.eq(ty) & rob.type_source.eq(srcn)]
        s = s.set_index("focal_bucket_name").reindex(BK)
        cell = (lambda k: f"{pct(s.loc[k, 'share'])}<br/>[{pct(s.loc[k, 'ci_lo'])}-{pct(s.loc[k, 'ci_hi'])}]") if srcn == "gold" \
            else (lambda k: pct(s.loc[k, "share"]))
        rows.append([ty.capitalize(), name, f"{int(s['n'].iloc[0]):,}"] + [cell(k) for k in BK])
tbl(rows, [1.5, 1.4, 0.8] + [0.98] * 6, font=7.4)
P("<b>What the analysis had to leave out.</b> Phone selfie cameras and non-Apple extra lenses have no reliable "
  f"35mm-equivalent, so they are excluded. That removes {excl.loc['portrait', 'excluded_share']:.0%} of phone portraits (mostly selfies) "
  f"against {excl.drop('portrait')['excluded_share'].min():.0%}-{excl.drop('portrait')['excluded_share'].max():.0%} "
  "for other types, so phone portraits are under-represented. Interchangeable-lens results are unaffected.")
rows = [["Type", "Selfie camera", "Other unresolved lens", "Kept in analysis", "Share excluded"]]
for ty, r in excl.iterrows():
    rows.append([ty.capitalize(), f"{int(r['front']):,}", f"{int(r['front_or_ultrawide'] + r['tele']):,}",
                 f"{int(r['resolved (in analysis)']):,}", pct(r["excluded_share"], 1)])
tbl(rows, [1.3, 1.2, 1.6, 1.4, 1.2])
caveat(f"These are Creative Commons Flickr photos, which lean toward enthusiasts, and {(FX['downloaded'] - gd['usable']) / FX['downloaded']:.0%} of the type labels come from a "
       f"classifier that is right about {tt_['weighted_accuracy']:.0%} of the time. The overall pattern is safe; differences of a point or two between types may not be.")
story.append(CondPageBreak(115 * mm))

# ================================================================== 2. THE TURNING POINT
H("2. The turning point: is the type enough to guess?")
qa("If you know a photo is a portrait or a landscape, can you guess its focal range?",
   f"No. Naming the most common range of the photo's type is right {TO['all']['type_only']:.0%} of the time. Always naming the single most common range, "
   f"without looking at anything, is right {TO['all']['majority']:.0%} of the time.")
fig("report_type_vs_pixels.png",
    "How often each way of guessing names the right one of six focal ranges, on photos by people no model trained on (lines: 95% CIs). "
    "Type-only uses the type the type model predicts, as it would have to in practice.")
P("Chapter 1 showed real differences between types. The test here is what they are worth. Each test photo was given the most common range for its "
  f"predicted type in the training photos ('{TO['all']['range_by_type']['portrait']}' for portraits, '{TO['all']['range_by_type']['landscape']}' for the other three types), "
  f"and compared with always saying '{TO['all']['majority_range']}', the most common range overall.")
B([f"<b>All cameras</b> ({TO['all']['n']:,} photos): the type adds {100 * TO['all']['type_minus_majority']:.1f} points (95% CI {100 * TO['all']['type_minus_majority_ci'][0]:+.1f} to "
   f"{100 * TO['all']['type_minus_majority_ci'][1]:+.1f}), which could be no gain at all.",
   f"<b>Interchangeable-lens cameras only</b> ({TO['ilc']['n']:,} photos), where the photographer chooses the lens and the types differ most: "
   f"{TO['ilc']['type_only']:.0%} against {TO['ilc']['majority']:.0%}, a gain of {100 * TO['ilc']['type_minus_majority']:.1f} points "
   f"({100 * TO['ilc']['type_minus_majority_ci'][0]:+.1f} to {100 * TO['ilc']['type_minus_majority_ci'][1]:+.1f}): again possibly none.",
   f"<b>In millimetres</b> it is the same story: guessing the median focal length of the type is typically {bench[TONLY]['median_error_pct']:.1f}% off, guessing the overall median "
   f"{bench[CONST]['median_error_pct']:.1f}%."])
P("The reason is the overlap in chapter 1's first chart. Even the most typical range for a type holds only about a third of its photos "
  f"(portraits at 35-69 mm: {RB['type_only_share_by_type']['portrait']:.0%} of them; landscapes at 24-34 mm: {RB['type_only_share_by_type']['landscape']:.0%}), so a perfect "
  "type label still leaves most of the uncertainty in place.")
P(f"<b>This is the turning point of the project.</b> If the answer is in the photo at all, it has to be in the picture itself. Reading the pixels is right "
  f"{TO['all']['final']:.0%} of the time, {100 * (TO['all']['final'] - TO['all']['type_only']):.0f} points better (chapter 4). The type still matters as the thing being studied: chapter 3 explains how "
  "it was learned, because every type-based number in chapter 1 rests on it.")
caveat("The type-only guess uses four broad types. Finer subjects (a bird, a concert, a headshot) could carry more information about the lens; "
       "this project did not test that. It also uses the predicted type, whose errors cost it a little.")
story.append(CondPageBreak(115 * mm))

# ================================================================== 3. TEACHING THE TYPE
H("3. Teaching the type: from CLIP to my own model")
qa("Can a model learn my definitions of portrait, landscape, mix and other?",
   f"Yes. CLIP, off the shelf, agrees with my held-out hand labels {tc_['weighted_accuracy']:.0%} of the time (population-weighted); a classifier trained on {gd['teacher_train']['n']} of my "
   f"labels reaches {tt_['weighted_accuracy']:.0%}, and my own image model, trained on that classifier's labels, {tm_['weighted_accuracy']:.0%} "
   f"(95% CI {cip(tm_['weighted_accuracy_ci'])}).")
fig("report_label_methods.png",
    f"Image-type methods on {mc['type_n']} held-out hand-labeled photos from {mc['type_n_photographers']} photographers "
    "(population-weighted accuracy, 95% CI).")

H("3.1 From CLIP to my hand labels", 1)
P("Training an image-type model needs tens of thousands of labeled photos. Five approaches were considered:")
B(["<b>CLIP zero-shot with 'framing' prompts</b> ('a close-up headshot', 'a wide view of a valley'). Rejected: "
   f"the prompts describe what lenses do, so labels would partly encode focal length. {fr['weighted_accuracy']:.0%} right on my held-out labels "
   f"(population-weighted).",
   "<b>CLIP zero-shot with content-only prompts</b> ('a photo of a person as the main subject', 'a photo of "
   f"mountains'): {cn['weighted_accuracy']:.0%}. Used only as the starting point and to spread the labeling queue over types.",
   "<b>Vision-language-model labeling</b> (Claude via the paid API, or an open model locally). Built, never run: "
   "the free option below proved accurate enough.",
   f"<b>My hand labels</b>: {gd['usable']:,} usable photos ({gd['by_class']['landscape']} landscape, {gd['by_class']['portrait']} portrait, "
   f"{gd['by_class']['other']} other, {gd['by_class']['mix']} mix) from {gd['photographers']} photographers, in about {gd['minutes_excluding_breaks']:.0f} "
   "minutes with the labeling app, which hides camera data and CLIP's guess so the labels stay independent. Labeling "
   f"{LA['compared']} of them again a week later gave the same type {LA['agreement']:.0%} of the time (3.5).",
   "<b>A teacher trained on my labels</b>: the average of a logistic regression and a support-vector classifier on frozen CLIP and DINOv2 image "
   f"features, trained on {gd['teacher_train']['n']} of my labels and scored on the other {gd['held_out']['n']} (different photographers). "
   "Chosen: it relabels all photos for free and matches my definitions."])
P(f"CLIP found only {tc_['weighted_recall']['landscape']:.0%} of the hand-labeled landscapes and {tc_['weighted_recall']['mix']:.0%} of the hand-labeled mixes. "
  f"More hand labels were still helping slightly: in cross-validation the teacher scored {lcv[0]['weighted']:.0%} with "
  f"{lcv[0]['n_labels']} labels, {lcv[1]['weighted']:.0%} with {lcv[1]['n_labels']}, {lcv[2]['weighted']:.0%} with {lcv[2]['n_labels']} and "
  f"{lcv[3]['weighted']:.0%} with {lcv[3]['n_labels']}.")

H("3.2 My own image model (the student)", 1)
P("The type model (student) learns from the teacher's labels on the training photos and runs on its own. Three versions were compared "
  f"by how often they agree with the teacher on {RV['type_students_n']:,} validation photos from {RV['type_students_people']:,} photographers; the soft-label "
  f"ConvNeXt-Tiny won (appendix C.3). The choice did not use the held-out labels; the winner was scored on them afterwards.")

H("3.3 How well it works", 1)
P(f"Scored on {tm_.get('n', gd['held_out']['n'])} held-out hand-labeled photos from {typem['gold_n_photographers']} photographers. 'Population-weighted' "
  "corrects for the labeling app showing rare types (mix) more often than they occur, so it estimates accuracy "
  "on photos as they actually come. Both columns carry 95% intervals (photographers resampled).")


def two(d):
    return (f"{d['raw_accuracy']:.1%}<br/>[{cip(d['raw_accuracy_ci'])}]",
            f"{d['weighted_accuracy']:.1%}<br/>[{cip(d['weighted_accuracy_ci'])}]", f"{d['weighted_macro_f1']:.2f}")


tbl([["Method", "Raw accuracy", "Population-weighted", "Macro-F1 (weighted)"],
     ["CLIP zero-shot (starting labels)", *two(tc_)],
     ["Teacher (trained on my labels)", *two(tt_)],
     [f"Final type model ({TYPE_NET} on teacher labels)", *two(tm_)]],
    [3.4, 1.5, 1.8, 1.4], highlight_rows=(3,))
sig = "a real difference" if dmt["ci"][0] > 0 or dmt["ci"][1] < 0 else "no clear difference"
P(f"Paired on the same photos, the type model is {dmc['diff'] * 100:+.0f} points against CLIP (95% CI {dmc['ci'][0] * 100:+.0f} to "
  f"{dmc['ci'][1] * 100:+.0f}) and {dmt['diff'] * 100:+.1f} points against the teacher it learned from ({dmt['ci'][0] * 100:+.1f} to "
  f"{dmt['ci'][1] * 100:+.1f}: {sig}).")
tbl([["Type", "Precision (predictions that are right)", "Recall (true cases found)"]] +
    [[c.capitalize(), pct(tm_["weighted_precision"][c]), pct(tm_["weighted_recall"][c])] for c in ("portrait", "landscape", "mix", "other")],
    [1.6, 3.2, 3.2])
P(f"(Population-weighted.) Mix is the hardest type: {tm_['weighted_recall']['mix']:.0%} of mixes are found. It sits by definition between portrait "
  "and landscape.")
fig("report_type_confusion.png", "Type model confusion matrix on the held-out hand labels, as sampled (rows: my label; "
    "columns: model).", width=FRAME_W * 0.46)

H("3.4 Why the labels had to change: CLIP's accuracy depended on the lens", 1)
P(f"CLIP is right on {TL['clip']['wide']:.0%} of photos under 35 mm ({TL['n_wide']} hand labels) but {TL['clip']['tele']:.0%} at 135 mm or longer ({TL['n_tele']}), a gap of "
  f"{100 * TL['clip']['tele_minus_wide']:.0f} points (95% CI {100 * TL['clip']['tele_minus_wide_ci'][0]:.0f} to {100 * TL['clip']['tele_minus_wide_ci'][1]:.0f}). "
  "Labels that depend on the lens could have distorted every focal-length-by-type number in chapter 1. The same gap for the teacher is "
  f"{100 * TL['teacher']['tele_minus_wide']:+.0f} points ({100 * TL['teacher']['tele_minus_wide_ci'][0]:+.0f} to {100 * TL['teacher']['tele_minus_wide_ci'][1]:+.0f}) and for the type model "
  f"{100 * TL['model']['tele_minus_wide']:+.0f} ({100 * TL['model']['tele_minus_wide_ci'][0]:+.0f} to {100 * TL['model']['tele_minus_wide_ci'][1]:+.0f}), neither clearly different from zero. By range:")
ab = typem["agreement_by_focal_bucket"]
rows = [["Focal range", "Photos", "Final model (weighted)", "CLIP (weighted)"]]
for k in BK:
    if k in ab:
        rows.append([k.capitalize(), ab[k]["n"], pct(ab[k]["model_accuracy_weighted"]), pct(ab[k]["clip_agrees_with_gold_weighted"])])
tbl(rows, [2, 1.2, 1.6, 1.6])

H("3.5 How consistent are my labels?", 1)
lci, kci = LA["ci95"]["agreement"], LA["ci95"]["kappa"]
P(f"About a week after labeling (median {LA['median_days_between_passes']:.0f} days), I labeled {LA['compared']} of the same photos again: "
  f"{LA['by_first_label']['portrait']} per first label, in random order, in a mode of the labeling app that hides the earlier label. "
  f"{LA['agreement']:.0%} got the same type twice (95% CI {lci[0]:.0%} to {lci[1]:.0%}; {LA['weighted_agreement']:.0%} when weighted to how common "
  f"each type is), and Cohen's kappa, which discounts the agreement expected by chance, is {LA['kappa']:.2f} ({kci[0]:.2f} to {kci[1]:.2f}). "
  f"{la_mix} of the {la_changed} changes involved mix, {la_mp} of them between mix and portrait: deciding whether the place is part of the "
  f"subject is the hardest call. My own image model agrees with my first labels {tm_['weighted_accuracy']:.0%} of the time on held-out photos, "
  "not far below how often I agree with myself.")
caveat(f"The labels come from one person. The second pass may be flattered by memory of the photos, and nobody else labeled them, so how "
       f"well the type definitions carry over to another labeler is unknown. Only {gd['held_out']['n']} photos do "
       "the scoring: groups of a few dozen swing by 10 points by chance, so single rows of the table above should not be compared with each other. The types also differ in how often "
       "they are shot long, which is part of any lens gap.")
story.append(CondPageBreak(115 * mm))

# ================================================================== 4. READING THE PIXELS
H("4. Reading the pixels: can a model see focal length?")
qa("Can a network look at a photo and say what focal length took it?",
   f"Yes, to within a typical {bC['median_error_pct']:.1f}% ({civ(bC['median_error_pct_ci'])}) of the true 35mm-equivalent value, with the right range {bC['range_accuracy']:.0%} of the time. "
   f"The first version was typically {b0['median_error_pct']:.1f}% off.")
H("4.1 The ladder of versions", 1)
fig("report_focal_progress.png", f"Typical error of each version on the same {N_TEST:,} test photos from {bench[CONST]['n_photographers']:,} photographers, with 95% CIs.")
P("<b>Read this ladder with care.</b> The versions before Phase C were trained on labels with the errors listed in chapter 6, and are scored here on the corrected ones. "
  "So the ladder as a whole mixes better labels, more photos and better networks; it is not a pure comparison of networks (4.2 has one). 'Typical error' is the median of "
  "|guess - truth| / truth; photos of people known to have several accounts are left out, because some older models had seen them in training.")
names = [(CONST, "Always the median"), (TONLY, "Type only"), (V0, "Original (one number)"), (VA1, "Range output, ConvNeXt-T 224"),
         (VA, "Range output, ConvNeXt-S 384"), (VB, "Phase B: + 3.5x data"), (VC0, "Phase C, first step: DINOv2 224 px"), (VC, f"Phase C (final): DINOv2 {PX} px")]
rows = [["Model", "Typical error", "95% CI", "Within 10%", "Within 25%", "Within 50%", "Off by 2x+", "Right range"]]
for k, lab in names:
    v = bench[k]
    rows.append([lab, f"{v['median_error_pct']:.1f}%", civ(v["median_error_pct_ci"]), pct(v["within_10pct"]),
                 pct(v["within_25pct"]), pct(v["within_50pct"]), pct(v["off_by_2x_or_more"], 1),
                 pct(v["range_accuracy"])])
tbl(rows, [2.5, 1.0, 1.1, 0.9, 0.9, 0.9, 0.9, 0.9], highlight_rows=(len(names),), font=7.6)
P(f"The first two rows guess a focal length in mm, so their 'right range' is the range that value falls in ({bench[CONST]['range_accuracy']:.0%}: the medians all sit in the standard range). "
  f"Chapter 2's {TO['all']['majority']:.0%} and {TO['all']['type_only']:.0%} name a range directly, which is the better guess.")
P(f"Paired on the same photos, the final model's typical error is {abs(pb['median_error_points']):.1f} points "
  f"lower than Phase B's (95% CI {pb['median_error_points_ci'][0]:+.1f} to "
  f"{pb['median_error_points_ci'][1]:+.1f}) and it names the right range {pb['range_accuracy_points']:+.1f} points more often "
  f"({pb['range_accuracy_points_ci'][0]:+.1f} to {pb['range_accuracy_points_ci'][1]:+.1f}). Against its own first step (224 px) it is {abs(pz['median_error_points']):.1f} points lower "
  f"({pz['median_error_points_ci'][0]:+.1f} to {pz['median_error_points_ci'][1]:+.1f}) and right {pz['range_accuracy_points']:+.1f} points more often. On all "
  f"{BM['all_test_photos'][VC]['n']:,} test photos, clean or not, its typical error is {BM['all_test_photos'][VC]['median_error_pct']:.1f}%.")

H("4.2 What made the difference", 1)
P("<b>A network that sees fine detail.</b> Network types were compared on the same "
  f"{pl['base']['n_train'] // 1000}K corrected training photos and the {RV['val_n']:,} validation photos: the fine-tuned ConvNeXt-Tiny reached "
  f"{pl['base']['median_error_pct']:.1f}%, the fine-tuned DINOv2 ViT-B <b>{pl['dino224']['median_error_pct']:.1f}%</b> at the same 224 px, better than the previous final model with three times the photos and a "
  "larger image. DINOv2 was pretrained, without labels, to describe image content in fine spatial detail, and its larger network (87 vs 28 million "
  "weights) plays a part too; the test does not separate the two. The pretrained weights are only a starting point, as ImageNet weights were for "
  "ConvNeXt: the focal-length model itself is trained on this project's photos.")
P("<b>A range instead of one number.</b> A model trained to output one number hedges toward the middle "
  "of the data, which made long lenses look shorter than they are. Predicting a probability for each of 48 "
  "focal lengths reduces that pull, and the spread of the probabilities doubles as a measure of how much the "
  "photo actually reveals.")
P("<b>More photos.</b> Phase B trained on about 3.5 times as many photos as Phase A; its error on the ladder fell from "
  f"{bA['median_error_pct']:.1f}% to {bB['median_error_pct']:.1f}%.")
P("<b>Larger images.</b> " + RV["resolution_text"])
P("Every test behind these choices, including what did not help, is in appendices C.1 and C.2.")

H("4.3 Is it overfitting?", 1)
P(f"The final model was scored the same way on {OV['train_sample']['n']:,} of its own training photos and on all "
  f"{OV['validation']['n']:,} validation photos (people not in training). Typical error: {OV['train_sample']['median_error_pct']:.1f}% against "
  f"{OV['validation']['median_error_pct']:.1f}%; right range {OV['train_sample']['range_accuracy']:.0%} against {OV['validation']['range_accuracy']:.0%}. "
  "It memorises its training photos, so only validation and test numbers are used in this report. Its uncalibrated 80% ranges held the truth "
  f"{OV['validation']['raw_80_range_coverage']:.0%} of the time on validation photos; calibration corrects this (5.1). Stronger regularisation (drop-path, a moving average of "
  "the weights) and half the learning rate were tried on 30,000 photos at 224 px; none beat the original settings by more than luck, and drop-path was worse (appendix C.2).")

story.append(CondPageBreak(110 * mm))
H("4.4 Where it is accurate, and by how much", 1)
fig("report_focal_by_range.png", "Typical error by true focal range for the three main versions.")
rows = [["Bias", "Ultra-wide", "Wide", "Standard", "Short tele", "Telephoto", "Super-tele"]]
for lab, v in (("Original", b0), ("Phase B", bB), ("Final", bC)):
    rows.append([lab] + [f"{v['bias_by_true_range_pct'][k]:+.0f}%" for k in BK])
tbl(rows, [2.0, 1, 1, 1, 1, 1, 1], font=7.8)
cam, cam0 = bC["median_error_pct_by_camera"], b0["median_error_pct_by_camera"]
P("Bias is the typical signed error: negative means the model guesses too short. "
  f"Telephoto went from {b0['bias_by_true_range_pct']['telephoto']:+.0f}% to {bias['telephoto']:+.0f}% and super-telephoto from "
  f"{b0['bias_by_true_range_pct']['super-tele']:+.0f}% to {bias['super-tele']:+.0f}%; some remains, because when a long-lens "
  "photo gives few clues, guessing toward common focal lengths is the best bet.")
P(f"By camera type, the final model's typical error is {cam['ilc']:.1f}% for interchangeable-lens cameras, "
  f"{cam['compact']:.1f}% for compacts and {cam['phone']:.1f}% for smartphones (originally {cam0['ilc']:.1f}%, "
  f"{cam0['compact']:.1f}% and {cam0['phone']:.1f}%). The phone figure flatters the model: most phone photos carry the same assumed 26 mm label.")
caveat("Each version was also scored on these test photos. The final model was chosen on validation photos, but earlier versions' test scores had already been seen, so its test score may "
       "be a little kind to it. The truth itself is camera data converted to 35mm-equivalent, which undetected crops and digital zoom make wrong for some photos.")
story.append(CondPageBreak(115 * mm))

# ================================================================== 5. WHEN TO BELIEVE IT
H("5. When to believe it")
wx = bC["interval_80_median_width_x"]
qa("How far can you trust one answer?",
   f"Use the model's own confidence. On the half of photos it is most sure about, its typical error is {bC['median_error_pct_confident_half']:.1f}%; on the other half, "
   f"{bC['median_error_pct_unsure_half']:.1f}%. Trust long-lens answers least: super-telephoto photos are typically {by_r['super-tele']:.0f}% off.")
fig("report_confidence.png", "Median error by the model's own confidence (final model, test photos).", max_h=40 * mm)

H("5.1 Honest ranges", 1)
P(f"After calibration, the 80% range contains the true focal length {pct(bC['interval_80_coverage'])} of the "
  f"time, and a typical range is a factor of "
  f"{wx:.2f} wide (for example {57 / wx ** .5:.0f}-{57 * wx ** .5:.0f} mm around a 57 mm guess). That average hides a pattern: it holds "
  f"{bC['coverage_by_true_range']['wide']:.0%} of the time for photos that are truly wide but only {bC['coverage_by_true_range']['telephoto']:.0%} for telephoto and "
  f"{bC['coverage_by_true_range']['super-tele']:.0%} for super-telephoto photos, so treat a long-lens range as too narrow.")

H("5.2 Reading a prediction", 1)
P("The predict tool prints, for example (a real test photo):")
callout(RV["example_prediction"], None)
B(["The <b>first number</b> is the single best guess (the median of the model's probabilities).",
   "<b>80% range</b>: in 8 of 10 cases overall, the true focal length lies inside this range (less often for long lenses, 5.1).",
   f"<b>Confident / moderately sure / unsure</b>: the model's range was among the narrowest, middle or widest third on validation photos, where the "
   f"typical error was {ct[0]:.0f}%, {ct[1]:.0f}% and {ct[2]:.0f}%.",
   "<b>ranges</b> adds up the probabilities within each of the six focal ranges."])

H("5.3 Where it is weak", 1)
B([f"<b>Long lenses</b>: typical error {by_r['telephoto']:.0f}% for telephoto and {by_r['super-tele']:.0f}% for super-telephoto photos, and super-telephoto photos are typically guessed "
   f"{-bias['super-tele']:.0f}% too short.",
   f"<b>Range borders</b>: {bC['range_within_one']:.0%} of estimates are in the right range or a neighbouring one, so a wrong range is nearly always the next one along."])
P(RV["group_notes"])
fig("report_step_change.png", "Change in right range from the 224 px step to the final 392 px model, by group, on two separate sets of photos. Appendix C.4 has every group, "
    "typical error included.")
P(RV["group_notes_why"])
fig("report_focal_confusion.png", f"Final focal model: confusion between focal ranges on all {BM['all_test_photos'][VC]['n']:,} test "
    "photos.", width=FRAME_W * 0.52)

story.append(CondPageBreak(65 * mm))
H("5.4 Does it read optics, or guess from the subject?", 1)
sc = bC["stereotype_check"]
lab = {"portrait, wide (<35mm) [counter-stereotype]": "Portraits shot wide (under 35 mm)",
       "portrait, 70-134mm [stereotype]": "Portraits shot at 70-134 mm",
       "landscape, 135mm+ [counter-stereotype]": "Landscapes shot at 135 mm or longer",
       "landscape, wide (<35mm) [stereotype]": "Landscapes shot wide (under 35 mm)",
       "non-landscape, 135mm+": "Everything but landscapes at 135 mm or longer"}
tbl([["Group", "Photos", "Right range", "Typical error", "Bias"]] +
    [[lab[k], f"{v['n']:,}", pct(v["range_accuracy"]), f"{v['median_error_pct']:.0f}%", f"{v['bias_pct']:+.0f}%".replace("-0%", "0%").replace("+0%", "0%") if abs(v["bias_pct"]) < 0.5 else f"{v['bias_pct']:+.0f}%"]
     for k, v in sc.items() if k in lab], [3.6, 1.2, 1.4, 1.4, 1.2])
pw, pt_ = sc["portrait, wide (<35mm) [counter-stereotype]"], sc["portrait, 70-134mm [stereotype]"]
lt, lw_, nl = (sc["landscape, 135mm+ [counter-stereotype]"], sc["landscape, wide (<35mm) [stereotype]"], sc["non-landscape, 135mm+"])
P("If the model only guessed from the subject, wide-angle portraits would score far worse than 'typical' portraits. "
  f"They score {pw['range_accuracy']:.0%} against {pt_['range_accuracy']:.0%}. Telephoto landscapes score {lt['range_accuracy']:.0%} against "
  f"{lw_['range_accuracy']:.0%} for wide ones and {nl['range_accuracy']:.0%} for other telephoto photos.")
P(RV["subject_gap_text"])
caveat("Confidence tells you how far off the model typically is in a group of similar photos, not whether one answer is right. The group comparisons above are descriptive: the groups "
       "overlap, the same people appear in several of them, and a difference seen on both sets of photos is more believable than one seen on a single set.")

story.append(CondPageBreak(60 * mm))
H("5.5 A model that can be shared, and a demo", 1)
P("Some of the photos the model learned from are non-commercial or no-derivatives, so its weights are not published. To make a public demo possible, I "
  f"trained a copy the same way on only the {OC['open_model']['n_train']:,} training photos whose licenses allow sharing (CC BY, CC BY-SA and public "
  f"domain), {OC['open_model']['n_train'] / fC['config']['n_train']:.0%} of the {fC['config']['n_train']:,} the main model learned from. On the same "
  f"{OC['test_photos']:,} test photos it does slightly worse:")
tbl([["Test photos", "Main model", "Shareable copy", "Difference (95% CI)"],
     ["Typical error", f"{OM['median_error_pct']:.1f}%", f"{OO['median_error_pct']:.1f}%",
      f"{OD['median_error_points']:+.1f} points ({ptci(OD['median_error_points_ci'])})"],
     ["Right range", pct(OM["range_accuracy"], 1), pct(OO["range_accuracy"], 1),
      f"{OD['range_accuracy_points']:+.1f} points ({ptci(OD['range_accuracy_points_ci'])})"],
     ["80% ranges holding the truth", pct(OM["interval_80_coverage"], 1), pct(OO["interval_80_coverage"], 1), "-"]],
    [2.6, 1.6, 1.6, 2.6])
tl, st_, sw, uw = BT["telephoto"], BT["super-tele"], BT["short tele"], BT["ultra-wide"]
OL = OC["on_open_licensed_test_photos"]
P(f"The loss is not spread evenly. Telephoto and super-telephoto photos are typically {tl['open_median_error_pct']:.0f}% and "
  f"{st_['open_median_error_pct']:.0f}% off, against {tl['main_median_error_pct']:.0f}% and {st_['main_median_error_pct']:.0f}% for the main model, and "
  f"ultra-wide photos {uw['open_median_error_pct']:.0f}% against {uw['main_median_error_pct']:.0f}% (only {uw['n']} photos). Wide and short-telephoto "
  f"photos do about as well or better: the copy names the short-telephoto range {sw['open_range_accuracy']:.0%} of the time against "
  f"{sw['main_range_accuracy']:.0%}. These per-range numbers carry no intervals. On the {OL['focal_dino']['n']:,} test photos that are themselves "
  f"openly licensed the gap is similar ({OL['focal_dino_open']['median_error_pct']:.1f}% against {OL['focal_dino']['median_error_pct']:.1f}%).")
P(f"The copy runs in a small web app, online at {link(SPACE, 'huggingface.co/spaces/saschabk/flickr-focal-length')} and on my "
  "computer (demo/app.py, built with Gradio). Online, the model runs in the visitor's browser, so photos never leave their device. Upload a photo and it shows the estimate, the 80% range, the "
  "confidence word from 5.2, the chance of each focal range and, when the photo's metadata holds one, the focal length the camera recorded and how "
  "far the estimate is from it. Like every number in this report, the estimate comes from the pixels only.")
fig("demo_screenshot.png", "The demo on a photo that is not from the dataset: about 52 mm (35mm-equivalent), 80% range 44-70 mm, confident.",
    width=FRAME_W * 0.6)
P(f"The weights are published at {link(MODEL_PAGE, 'huggingface.co/saschabk/flickr-focal-length')} under CC BY-SA, in case they count as "
  "derived from the CC BY-SA photos, with a list crediting every photo the copy learned from or was calibrated on: its title, the "
  "photographer's Flickr account, the photo's page and its license.")
P("For the browser, the copy is stored with 8-bit weights, a 90 MB download instead of 345 MB. My first version also rounded the values "
  "passed between layers to 8 bits. It was faster, but it moved one example photo's estimate from 66 to 55 mm, because a few of those "
  "values are far larger than the rest. Rounding only the weights keeps the answers: "
  f"on {BC['photos']} random test photos the browser copy's estimates were typically {BC['estimate_gap_pct']['median']:.1f}% from "
  f"the full model's, it named the same focal range for {BC['same_range']:.1%} of them, and its typical error was "
  f"{BC['median_error_pct']['browser']:.2f}% against {BC['median_error_pct']['full']:.2f}%. On 21 photos, including a sideways phone "
  "photo, a PNG and a 24-megapixel image, the page in a browser gave the same estimates as the Python code to 0.01 mm.")
story.append(CondPageBreak(115 * mm))

# ================================================================== 6. WHAT WENT WRONG
H("6. What went wrong, and what it changed")
qa("What did checking the work change?",
   "Labels, splits, scores and some conclusions. Cameras were mislabelled, people with several accounts sat on both sides of the test, cropped photos slipped through, and some "
   "claims in earlier editions had never been measured.")
P("The main table is in 6.2; it is why the numbers here differ from the first edition's.")
H("6.1 Safeguards from the first methodology review", 1)
tbl([["Concern", "Safeguard"],
     ["Labels could encode lens effects", "Content-only prompts; written labeling rules; the labeling app hides camera data and CLIP's guess"],
     ["Pooled results mix camera eras", "Every result split by camera type; year trends from a balanced subset"],
     ["Excluding phone lenses could bias types", "iPhone ultra-wides resolved; exclusions counted per type (1.10)"],
     ["Label noise could fake precision", "Photographer-level bootstrap confidence intervals; hand vs machine label comparison"],
     ["Hand labels sampled unevenly", "Stratified labeling queue, with reweighting to population shares"],
     ["Type-only baseline could cheat", "Baseline uses the type model's predicted type, never the true label"],
     ["Focal model could guess from the subject", "Stereotype check: wide-angle portraits and telephoto landscapes scored separately (5.4)"],
     ["35mm conversion unverified", "Small check against embedded camera values (1.2); full validation script needs a Flickr API key"]],
    [2.6, 5.4])
story.append(CondPageBreak(90 * mm))
H("6.2 What the full review of 2 December 2026 found and fixed", 1)
P("Every method, script and number was re-examined. The most important problems, and what was done:")
tbl([["Problem found", "Effect", "Fix"],
     ["Nikon Coolpix compacts (model names E####) were treated as smartphones", "3,633 photos (1,770 downloaded) got a false 26 mm",
      "Resolved from sensor data; models retrained"],
     ["Other wrong or missing crop factors (iPhone telephoto modules, some compacts)", "With the above, 6,341 35mm values changed (1,531 newly resolved)",
      "Corrected and documented in data/reference"],
     ["The same person with several accounts could be in both training and test", "740 test photos were affected; older scores looked slightly too good",
      "Accounts linked; affected photos excluded or kept on one side; all models scored on 'clean' photos"],
     ["The 'likely cropped' filter accepted some crops (square, 5:4, 4:3 from 3:2 cameras)", "Cropped photos with misleading focal lengths in training and scoring",
      f"Compared with each camera's native shape: {FX['dropped_by_aspect_filter']:,} photos dropped"],
     ["Accuracy figures mixed raw and population-weighted numbers; intervals were attached to the wrong one", "Type accuracy overstated by 2-3 points in places",
      "Both always shown and named"],
     ["Dates before the camera existed (unset clocks)", "Most '2000-2003' interchangeable-lens photos were misdated", "Removed from the time charts (1.6)"],
     ["The predict tool ignored photo rotation; its confidence wording used fixed cut-offs that a 48-bin model cannot reach", "Wrong answers for rotated phone photos; 'confident' almost never shown",
      "Rotation applied; cut-offs set from validation photos"],
     ["The labels first set aside for choosing the type model were the teacher's own training labels",
      "The teacher scores 98.7% on them but 88.4% when cross-validated; a model that copies the teacher inherits the advantage",
      "Type models compared on validation photos instead (appendix C.3)"],
     ["Text claims that had not been measured", "For example 'test photos touched only once'", "Removed, measured or reworded"]],
    [3.2, 2.7, 2.6], font=7.6)
P("<b>What the label fix was worth.</b> On the photos whose value changed, the previous model's guesses (trained on the "
  "wrong values) were typically 15% from the corrected value but 37% from the old one.")
H("6.3 What the 3 December edition corrected", 1)
B(["<b>Group comparisons.</b> Earlier editions named a few groups in which the 392 px model got worse after the numbers had been seen, which makes luck look like a finding. Every group "
   "is now compared, on two sets of photos (5.3, appendix C.4). The short-telephoto and wide-portrait drops hold up in both sets; the drop for portraits at 70-134 mm does not clearly repeat on the second.",
   f"<b>'Standard, telephoto and super-telephoto typical error improved.'</b> Tested properly, standard ({GT['standard']['err_diff']:+.1f} points, 95% CI {ptci(GT['standard']['err_ci95'])}) and super-telephoto "
   f"({GT['super-tele']['err_diff']:+.1f}, {ptci(GT['super-tele']['err_ci95'])}) did. Telephoto's change ({GT['telephoto']['err_diff']:+.1f}, {ptci(GT['telephoto']['err_ci95'])}) could be no change, though its "
   f"right range did improve ({GT['telephoto']['range_diff']:+.1f} points, {ptci(GT['telephoto']['range_ci95'])}).",
   "<b>'The model still partly assumes landscapes are wide.'</b> That came from 186 test photos. On validation photos the same comparison shows almost no gap, so it is now stated as uncertain (5.4).",
   "<b>CLIP's lens bias</b> (3.4) and <b>the type-only result</b> (chapter 2) now carry intervals; before, they were stated without one.",
   "<b>Numbers.</b> Portraits under 35 mm were right 72.5% of the time at 224 px (the 2 December edition said 72%)."])
caveat("A review finds what it looks for. The remaining known gaps are in 7.2, and some can only be closed with new data (labels from a second person, or camera-written focal lengths through the Flickr API).")
story.append(CondPageBreak(115 * mm))

# ================================================================== 7. MEANING, LIMITS, NEXT
H("7. What the results mean, and what is next")
H("7.1 What the results do and do not mean", 1)
B(["They describe <b>Creative Commons, safe-for-work Flickr photos</b>, which lean toward enthusiast "
   "photography; they are not a census of all photography.",
   "Focal lengths are <b>35mm-equivalent fields of view</b>, never physical millimetres or sensor sizes.",
   f"Type-based statistics inherit the type labels' errors (the teacher is right about {tt_['weighted_accuracy']:.0%} of the time); the hand-vs-machine check (1.10) "
   "found no large distortion, but cannot exclude small ones.",
   "Without the lens model, a zoom resting at 70 mm and a 70 mm prime look the same, so single-value peaks "
   "partly reflect which zoom lenses exist.",
   "Crops that keep a standard shape, and digital zoom, are not detectable and add noise to the focal labels."])
H("7.2 Limitations", 1)
B(["<b>No lens model</b> in the data, so primes and zooms cannot be separated (1.5).",
   "<b>Undetected crops and digital zoom</b> make some focal labels wrong, and non-Apple phones' main cameras are assumed to be 26 mm. The 35mm "
   f"conversion has only been checked on {ex['n']} photos.",
   f"<b>Hand labels come from one person.</b> Labeling {LA['compared']} again blind a week later gave the same type {LA['agreement']:.0%} of the "
   f"time (kappa {LA['kappa']:.2f}), most changes involving mix (3.5); another person might draw the lines differently. Every label was drawn "
   "from the type-balanced queue, so population-weighted accuracy relies on reweighting.",
   "<b>The test photos were scored for each model version</b>, not once. The final model was chosen on validation photos, which limits but does not "
   "remove optimism.",
   "<b>Some photos cannot reveal their focal length</b> (flat or featureless subjects); the model can only flag them.",
   "<b>Long lenses</b> remain the weak spot (5.3), and the 80% ranges hold the truth less often for them than promised (5.1).",
   "<b>Short-telephoto photos and portraits under 35 mm</b> are given the right range less often by the final model than by its 224 px step (5.3).",
   "<b>Some guessing from the subject</b> probably remains for wide portraits and telephoto landscapes; how much is uncertain (5.4).",
   f"<b>Mix</b> is the least reliable type ({tm_['weighted_recall']['mix']:.0%} found).",
   "<b>Phone selfies</b> are excluded from the focal analysis, so phone portraits are under-represented.",
   "<b>Image licenses</b>: some photos are non-commercial or no-derivatives; use them for personal research only "
   "and do not redistribute them. The shareable copy (5.5) learned only from openly licensed photos."])
H("7.3 Next steps", 1)
B(["<b>Ask a second person to label</b> a few hundred of the same photos, to test whether the type definitions hold for someone else, "
   "and label a few hundred from the random queue.",
   "<b>Run the GeoCalib benchmark</b> once it is installed, to compare against a published geometry-based method.",
   "<b>Validate the 35mm conversion</b> with a free Flickr API key (scripts/08_validate_f35.py) and drop "
   "photos whose camera data is contradicted.",
   "<b>Replace the 26 mm assumption</b> for non-Apple phones with each model's published equivalent.",
   "<b>Add more data</b>: about 150K more photos with focal lengths are available.",
   RV["next_step_ensemble"],
   "<b>If naming short-telephoto photos or wide portraits matters most</b>, the 224 px model is still saved (models/focal_dino224.pt); on photos overall the 392 px model is better."])
story.append(CondPageBreak(115 * mm))

# ================================================================== APPENDICES
H("Appendix A. How the project was designed")
H("A.1 Goals", 1)
B(["<b>Part 1 - classify</b> photos as portrait, landscape, mix or other, with my own trained model (chapter 3).",
   "<b>Part 2 - research</b> which focal lengths each type is shot with (chapter 1).",
   "<b>Part 3 - predict</b> the focal length a photo was shot at, from its type (chapter 2) and from its pixels (chapters 4 and 5)."])
H("A.2 Design principles", 1)
B(["<b>35mm-equivalent everywhere</b> (1.2): the only focal length that is comparable across cameras and "
   "visible in pixels.",
   "<b>Split by person.</b> Each photographer's photos all go to training, validation or test (80/10/10), "
   "so test scores measure how the models do on people they have never seen. "
   f"{FX['linked_accounts']} accounts that belong to {FX['linked_people']} people were found and tied together; where one person's "
   "accounts fell into different splits, the photos were left out or kept on one side.",
   "<b>Never crop for focal length.</b> Cropping changes the apparent focal length, so focal-length models see "
   f"the whole frame, scaled and padded to a square. {FX['dropped_by_aspect_filter']:,} photos whose shape does not match their "
   "camera's native shape (likely cropped) are left out of focal training and scoring.",
   "<b>Choose on validation photos, report on test photos.</b> Settings and methods were picked on the validation split (or by "
   "cross-validation on the teacher's share of my labels). The test photos are for the final scores. "
   "They are not perfectly untouched: each earlier model version was also scored on them, so a small amount of "
   "'choosing the winner' could have leaked in.",
   "<b>Split results by camera type</b> and never report a single pooled 'best focal length' (1.4).",
   "<b>Honest uncertainty.</b> Percentages carry 95% confidence intervals from resampling whole photographers, "
   "so one prolific photographer cannot make a result look more certain than it is.",
   "<b>Score on data no model has seen.</b> Image-type accuracy is measured only on hand-labeled photos that "
   "neither the teacher nor the type model was trained on."])
story.append(CondPageBreak(115 * mm))
H("A.3 The pipeline", 1)
fig("report_pipeline.png",
    "How the pieces fit together. Blue outlines mark the two final models. The data lane feeds "
    "both model lanes; the type lane learns from my hand labels; the focal lane learns from camera data.")
story.append(CondPageBreak(60 * mm))
tbl([["Step", "Script", "What it does"],
     ["1", "01_prepare_metadata.py", "Parse focal lengths, resolve crop factors, compute 35mm-equivalent, split by person, add year"],
     ["2", "02_download_images.py", "Download a seeded random sample of images through Flickr's oEmbed endpoint (resumable)"],
     ["3", "03_pseudo_label.py", "CLIP zero-shot image-type labels (the starting point)"],
     ["4", "04_label_tool.py", "Desktop app for hand-labeling image types (--relabel: a blind second pass)"],
     ["20", "20_label_agreement.py", "Compare the blind second pass with the first labels (3.5)"],
     ["11", "11_train_teacher.py", "Teacher classifier trained on my hand labels; relabels every image"],
     ["5", "05_train.py", "Train the type model and the focal models (one-number or range output; --open-licenses: shareable photos only)"],
     ["13", "13_calibrate_focal.py", "Calibrate the focal model's 80% ranges and confidence levels on validation photos; write test predictions"],
     ["12", "12_focal_benchmark.py", "Score every focal model (and GeoCalib, once installed) on the same test photos"],
     ["17, 18", "17_check_overfitting.py, 18_compare_steps.py", "Overfitting check; every group compared between the 224 px step and the final model, the type-only test and the lens test"],
     ["9", "09_compare_methods.py", "Compare alternative methods (frozen-feature models, prompt variants)"],
     ["6", "06_eda.py + notebooks/eda_results.ipynb", "The exploratory analysis, charts and tables (chapter 1)"],
     ["7", "07_predict.py", "Run both final models on any photo"],
     ["21", "21_compare_open_model.py", "Compare the shareable copy with the main model on the same test photos (5.5)"],
     ["-", "demo/web, demo/app.py", "The demo of the shareable copy: online in the browser, or on this computer (5.5)"],
     ["22", "22_publish_hf.py", "Publish the shareable copy (weights, credits, an 8-bit copy for browsers) and the demo (5.5)"],
     ["15", "15_find_linked_accounts.py", "Find accounts that belong to the same person, so they cannot straddle the splits"],
     ["8, 10", "08_validate_f35.py, 10_vlm_label.py", "Optional, not run: crop-factor validation via the Flickr API; vision-language-model labeling"],
     ["16, 14", "16_collect_facts.py, report_charts.py, 14_build_report.py", "Collect the counts; build this report"],
     ["19", "19_build_summary.py", "Build the two-page summary"]],
    [0.7, 2.6, 5.1], font=7.6)
story.append(CondPageBreak(115 * mm))

H("Appendix B. Data choice and the 35mm conversion")
H("B.1 Choosing the dataset", 1)
tbl([["Candidate", "Verdict", "Why"],
     ["FlickrExif (2025)", "Chosen", "356K photos sampled evenly over 2000-2025 with camera data; tiny metadata file; "
                                     "images fetched on demand"],
     ["YFCC100M", "Not used", "Photos stop in 2014 (before smartphones dominated); camera data in a separate "
                              "100M-row file behind access requests"],
     ["Unsplash Lite", "Not used", "Only 25K curated stock-style photos, and the same physical-only focal length"],
     ["RAISE / MIT-Adobe FiveK", "Not used", "Full camera data in RAW files, but only 5-8K photos from a handful of cameras"],
     ["Flickr API scrape", "Optional check", "Gives the camera's own 35mm value and lens model, but needs an API key "
                                             "and runs at 3,600 photos per hour"]],
    [1.6, 1.1, 5.4], bold_first_col=True)
P("<b>Separate camera-data table versus images with embedded data.</b> The resized images Flickr serves keep "
  f"almost no camera data (103 of {FX['downloaded']:,} downloads still contain a focal length), so a table like FlickrExif is the "
  f"only source. Its advantage is that the population analysis in chapter 1 runs on all {FX['with_f35'] // 1000}K photos without "
  "downloading any; images are only needed for the models.")
story.append(CondPageBreak(95 * mm))
H("B.2 Where each 35mm-equivalent value comes from", 1)
P("Smartphones go to their own table; for every other camera the first source that knows it wins:")
tbl([["Source (in order)", "Photos", "What it covers"],
     ["1. Smartphone table", f"{src['phone_table']:,}", "the main camera's known equivalent for Apple; <b>26 mm assumed for every other "
      "brand's main camera</b>; iPhone telephoto and ultra-wide modules resolved"],
     ["2. Corrections", f"{src['correction']:,}", "database entries found to be wrong and checked against camera reviews (6.2)"],
     ["3. lensfun database (exact make and model)", f"{src['lensfun']:,}", "DSLRs, mirrorless cameras, many compacts"],
     ["4. lensfun, fuzzy model match", f"{src['lensfun_fuzzy']:,}", "spelling variants of the same cameras"],
     ["5. openMVG sensor-size database", f"{src['sensor_db']:,}", "compact cameras (sensor width and height)"],
     ["6. Hand-written overrides", f"{src['override']:,}", "cameras missing from the databases"],
     ["Not resolved", f"{FX['unresolved_with_focal']:,}", f"unknown cameras ({FX['unresolved_no_source']:,}); phone selfie cameras and non-Apple extra "
      f"lenses ({FX['unresolved_phone']:,}), left out rather than guessed; impossible values"]],
    [3.0, 1.1, 4.9])
P(f"Together these resolve {FX['f35_share']:.1%} of photos that have a focal length. Phones needed care: a selfie camera or 3x telephoto "
  "would get a wrong value from the main camera's crop factor. Apple's telephoto and ultra-wide modules are recognised by their physical "
  "focal length and given their published equivalents; selfie cameras and non-Apple extra lenses are counted but not guessed. "
  f"Non-Apple main cameras are <b>assumed</b> to be 26 mm ({FX['downloaded_by_source']['phone_table']:,} downloaded photos come from the phone table in total, "
  "Apple included). A script that compares these values with camera-written ones through the Flickr API exists, but needs a free API key and has not been run; "
  "the small embedded-data check in 1.2 is the only independent test so far.")
story.append(CondPageBreak(115 * mm))

H("Appendix C. Every approach and test")
H("C.1 Focal-length approaches, in order", 1)
tbl([["Approach", "Result (typical error, clean test photos unless noted)", "Decision"],
     ["Baselines: always the training median / the median of the predicted type",
      f"{bench[CONST]['median_error_pct']:.0f}% / {bench[TONLY]['median_error_pct']:.0f}%", "Kept as yardsticks"],
     ["Frozen CLIP + DINOv2 features with a linear model / small network",
      f"{lin['median_error_pct']:.1f}% / {fz[best_fz]['median_error_pct']:.1f}% (best: {best_fz.split(': ')[1]})",
      "Beaten by fine-tuning"],
     ["Fine-tuned ConvNeXt-Tiny, 224 px, one number + 6 ranges",
      f"{b0['median_error_pct']:.1f}%; long lenses guessed {-b0['bias_by_true_range_pct']['telephoto']:.0f}-"
      f"{-b0['bias_by_true_range_pct']['super-tele']:.0f}% too short", "Original model"],
     ["Range output: probabilities over 48 focal lengths (8-2000 mm), long lenses up-weighted",
      f"{bA1['median_error_pct']:.1f}%; adds an estimate, a range and a confidence", "Kept"],
     ["Larger network (ConvNeXt-Small) at 384 px", f"{bA['median_error_pct']:.1f}%", "Replaced"],
     ["3.5x more training photos (Phase B)", f"{bB['median_error_pct']:.1f}%", "Replaced"],
     ["Fine-tuned DINOv2 ViT-B at 224 px on corrected labels (Phase C, first step)", f"{bench[VC0]['median_error_pct']:.1f}%", "Start of the next row"],
     [f"<b>Fine-tuned DINOv2 ViT-B, continued at {PX} px (Phase C)</b>",
      f"<b>{bC['median_error_pct']:.1f}%</b>", "<b>Final model</b>"],
     ["Calibration (temperature fitted on validation photos)",
      f"80% ranges hold the truth {bC['interval_80_coverage']:.0%} of the time (uncalibrated: {bC['interval_80_coverage_raw']:.0%})", "Kept"],
     ["GeoCalib (ECCV 2024 single-image calibration)",
      "Measures field of view from geometry; trained on vertical fields of view of 20-105 degrees", "Benchmark only; not installed, so not run"],
     ["Person-detector rules; ordinal loss", "Detector rules measure framing (circular); ordinal loss promises small gains", "Not tested"]],
    [3.0, 3.4, 1.6], font=7.2)
P("<b>Why GeoCalib is a benchmark only.</b> GeoCalib measures field of view from straight lines and the horizon. "
  "Using it inside the predictions would make part of the answer come from someone else's specialist model, so it serves "
  "only as an external yardstick. Its training covered vertical fields of view of 20-105 degrees, so long telephoto shots are outside what it "
  "learned; the benchmark therefore also scores a subset within that range.")
H("C.2 Tests on validation photos", 1)
rows = [["Tested on validation photos", "Typical error", "Right range", "Verdict"]]
for r_ in RV["validation_table"]:
    rows.append([r_["name"].replace("  ", "&nbsp;&nbsp;&nbsp;"), f"{r_['median_error_pct']:.1f}%", pct(r_["range_accuracy"], 1) if r_.get("range_accuracy") is not None else "-", r_["verdict"]])
tbl(rows, [4.2, 1.2, 1.1, 2.4], font=7.6)
P(RV["validation_note"])
H("C.3 Image-type students", 1)
rows = [["Student", "Trained on", "Agrees with teacher", "95% CI", "Macro-F1", "Verdict"]]
hl = []
for i, s_ in enumerate(RV["type_students"]):
    rows.append([s_["name"], s_["labels"], pct(s_["agreement"], 1), cip(s_["agreement_ci"]), f"{s_['macro_f1']:.3f}", s_["verdict"]])
    if s_["verdict"].startswith("Chosen"):
        hl.append(i + 1)
tbl(rows, [2.4, 2.2, 1.1, 1.5, 1.4, 1.6], highlight_rows=tuple(hl), font=7.6)
P(f"Compared on {RV['type_students_n']:,} validation photos the teacher never learned from. (It did learn from the {gd['teacher_train']['n']} hand labels first set aside for choosing, so scores there are "
  "too high to trust and were not used; see 6.2.) " + RV["type_students_comment"])
story.append(CondPageBreak(110 * mm))
H("C.4 Every group: 224 px step against the final 392 px model", 1)
K = SC["test"]["n_comparisons"]


def cell_(g, nm, d=1):
    star = "**" if g[nm + "_ci_strict"][0] > 0 or g[nm + "_ci_strict"][1] < 0 else "*" if g[nm + "_ci95"][0] > 0 or g[nm + "_ci95"][1] < 0 else ""
    return f"{g[nm + '_diff']:+.{d}f} [{g[nm + '_ci95'][0]:+.{d}f}, {g[nm + '_ci95'][1]:+.{d}f}]{star}"


GL = {"All photos": "All photos", "ilc": "Interchangeable-lens", "compact": "Compact / bridge", "phone": "Smartphone"}
rows = [["Group", "Test photos", "Right range, 224 to 392 px", "Right range change, test", "Right range change, validation", "Typical error change, test", "Typical error change, validation"]]
for g in SC["test"]["groups"]:
    v = GV[g["group"]]
    nm_ = GL.get(g["group"], g["group"])
    rows.append([nm_[0].upper() + nm_[1:], f"{g['n']:,}", f"{g['range_old']:.1f}% to {g['range_new']:.1f}%", cell_(g, "range"), cell_(v, "range"), cell_(g, "err", 2), cell_(v, "err", 2)])
tbl(rows, [2.0, 0.8, 1.5, 1.6, 1.6, 1.6, 1.8], font=6.9)
P(f"Changes are in percentage points with 95% intervals (people resampled {SC['draws']:,} times, both models on the same resampled photos). One star: the 95% interval excludes zero. Two stars: "
  f"so does the stricter interval that allows for {K} comparisons at once (0.05 / {K}). Negative typical error is better; positive right range is better. The validation photos ({SC['val']['n']:,}, "
  f"{SC['val']['people']:,} other people) chose the training round by overall error, so they are separate from the test photos but not untouched. "
  "Right range here means the range the mm estimate falls in; 4.2 quotes the validation change by most probable range (C.2), so the two differ slightly, and intervals can differ by about 0.1 from "
  "chapter 4's, which used fewer resamples.")
story.append(CondPageBreak(115 * mm))

H("Appendix D. Training, timeline and reproduction")
H("D.1 Timeline", 1)
tbl([["Stage", "Photos", "What happened"],
     ["Smoke test", "300", "Built and tested every pipeline step end to end"],
     ["Methodology review", "-", "Eight safeguards added (6.1)"],
     ["Pilot", "6,034", "Compared fine-tuning vs frozen-feature models; prompt variants; GeoCalib considered"],
     ["Full run", "38,306", "CLIP labels, both models trained, first EDA"],
     ["EDA notebook", "38,306", "Every summary table with charts and confidence intervals"],
     ["Hand labels + teacher", f"{gd['usable']:,} labeled", "Teacher trained on my labels; all photos relabeled; type model retrained"],
     ["Focal Phase A", "38,306", "Range output, larger network at 384 px, calibration"],
     ["Focal Phase B", f"{FX['downloaded']:,}", "3.5x more training photos; EDA refreshed"],
     ["Full review and Phase C", f"{FX['downloaded']:,}", "Labels, splits and scoring corrected; teacher and type model redone; new focal backbone; every number recomputed (6.2)"],
     ["Focal at 392 px", f"{FX['downloaded']:,}", "Phase C model trained on at 392 px; adopted by the rule set beforehand (4.2)"],
     ["Report reorganised", "-", "Around one question; every group retested on two sets of photos (6.3)"],
     ["Blind second labeling pass", f"{LA['compared']} labeled", f"Same type {LA['agreement']:.0%} of the time a week later (3.5)"],
     ["Shareable copy and demo", f"{OC['open_model']['n_train']:,}", "Focal model retrained on openly licensed photos only; demo online, running in the browser (5.5)"]],
    [1.6, 1.1, 5.3])
H("D.2 Compute and software", 1)
P("Everything ran on one desktop: an NVIDIA RTX 3080 (10 GB), 32 GB RAM, Windows 10, Python 3.10, PyTorch with "
  "CUDA, timm, open_clip, scikit-learn, pandas and matplotlib. The final focal model trained for "
  f"6 passes over {fC['config']['n_train']:,} photos at 224 px (about {hrs['focal_dino224']:.1f} hours) and {fC['config']['epochs']} at {PX} px (about {hrs['focal_dino392']:.1f} hours), in a 'gentle' mode that "
  "uses little memory so the computer stays usable. The shareable copy (5.5) took about an hour and a half. No paid services were used.")
H("D.3 Reproducing the work", 1)
tbl([["Order", "Command (from the project folder)"]] + [[str(i + 1), c] for i, c in enumerate(RV["commands"])], [0.6, 7.4], font=7.6)
story.append(CondPageBreak(115 * mm))

H("Appendix E. Glossary")
tbl([["Term", "Meaning"],
     ["35mm-equivalent focal length", "Focal length times the sensor's crop factor: the focal length that gives the same field of view on a full-frame (36 x 24 mm) sensor. Comparable across all cameras."],
     ["Focal ranges", "Ultra-wide under 24 mm, wide 24-34, standard 35-69, short tele 70-134, telephoto 135-299, super-tele 300 mm and longer."],
     ["Typical error", "The median of |guess - truth| / truth (measured on a log scale, so too long and too short count alike). Half of photos are closer than this, half further."],
     ["Stops", "Doublings of focal length: 1 stop = 2x, 0.3 stops is about 23%."],
     ["Within 25%", "Share of photos whose estimate is within +/-25% of the truth."],
     ["Right range / within one", "The range containing the estimate is the true one / is at most one range away."],
     ["95% confidence interval (CI)", "The range the true value plausibly lies in, from resampling whole photographers (500 times for the data story, 1,000-10,000 for model scores)."],
     ["Held-out", "Photos (or photographers) never used in training; the only fair test."],
     ["Clean test photos", "Test photos of photographers without linked accounts: fair to old and new models alike."],
     ["Population-weighted", "Accuracy reweighted to how often each kind of photo really occurs, undoing the labeling app's oversampling of rare types."],
     ["Teacher / student", "The teacher is a simple classifier trained on my hand labels; it labels all photos; the type model (student) learns from those labels."],
     ["Calibration / coverage", "Adjusting the model so its '80% range' really contains the truth 80% of the time; coverage is how often it does."],
     ["Precision / recall", "Of the photos predicted as a type, the share that are right / of the photos truly of a type, the share found."],
     ["Paired comparison", "Both models are scored on the same photos, so differences between photos cancel out and small real differences show up."]],
    [2.1, 5.9], bold_first_col=True, font=7.3)
H("Appendix F. Sources")
B(["Ramos, R. et al. (2025). Processing and acquisition traces in visual encoders: What does CLIP know about "
   "your camera? ICCV 2025. Dataset: huggingface.co/datasets/CTU-OU/FlickrExif (CC BY 4.0).",
   "Oquab, M. et al. (2023). DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193. Weights: timm vit_base_patch14_dinov2.lvd142m (Apache-2.0).",
   "Veicht, A. et al. (2024). GeoCalib: Learning Single-image Calibration with Geometric Optimization. ECCV 2024, arXiv:2409.06704. "
   "github.com/cvg/GeoCalib (code Apache-2.0, weights CC BY 4.0).",
   "lensfun camera database (CC BY-SA 3.0); openMVG CameraSensorSizeDatabase.",
   "CLIP ViT-L/14 (DataComp-XL weights, open_clip); ConvNeXt (timm)."])

# ------------------------------------------------------------------ build
doc = Doc(OUT)
doc.multiBuild(story)
print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")

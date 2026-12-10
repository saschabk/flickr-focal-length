"""Step 19 - build the two-page project summary (reports/Flickr_Focal_Length_Summary.pdf).

A short version of the report for readers with two minutes: the question, the headline numbers, how it was done,
what went wrong and the limits. Numbers come from the same result files as the report and README, so re-running
after new results keeps all three consistent. Charts: reports/figures/report_* (report_charts.py).

Run:  python scripts/19_build_summary.py
"""
import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, PageTemplate, Paragraph, Spacer, Table,
                                TableStyle)

from flickrfocal import paths

R, F = paths.REPORTS, paths.FIGURES
OUT = R / "Flickr_Focal_Length_Summary.pdf"
TITLE = "Can a photo tell you what lens took it?"
REPO = "https://github.com/saschabk/flickr-focal-length"
REPORT_URL = REPO + "/blob/main/reports/Flickr_Focal_Length_Report.pdf"
SPACE = "https://huggingface.co/spaces/saschabk/flickr-focal-length"

# ------------------------------------------------------------------ numbers (same sources as the README)
L = lambda n: json.loads((R / n).read_text(encoding="utf-8"))  # noqa: E731
FX, BM, TY, ST = L("facts.json"), L("focal_benchmark.json"), L("type_metrics.json"), L("focal_step_comparison.json")
b, RB = BM["clean_test_photos"], BM["range_baselines"]
C = b["Phase C: DINOv2 ViT-B, corrected labels"]
CONST = b["Constant: always the training median"]["median_error_pct"]
G = TY["gold_scores"]
m, cl = G["model"], G["clip_zero_shot"]
gd, ex = FX["gold"], FX["embedded_exif_check"]
TO, TL = ST["type_only"]["all"], ST["type_by_lens"]
LA = L("label_agreement.json")  # 20_label_agreement.py: blind second pass over hand-labeled photos
OC = L("open_model_comparison.json")  # 21_compare_open_model.py: the shareable copy behind the demo
eda = {(r["camera_type"], r["type_label"]): r for r in csv.DictReader(open(R / "eda_type_summary.csv", encoding="utf-8"))}
PT, LS = eda[("ilc", "portrait")], eda[("ilc", "landscape")]

pc = lambda x, d=0: f"{x * 100:.{d}f}%"  # noqa: E731

# ------------------------------------------------------------------ fonts & styles (as in the report)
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
TINT, HEAD_BG = colors.HexColor("#eef4fc"), colors.HexColor("#efeee9")

S = {
    "eyebrow": ParagraphStyle("eyebrow", fontName=BOLD, fontSize=8, leading=10, textColor=ACCENT, spaceAfter=4),
    "title": ParagraphStyle("title", fontName=BOLD, fontSize=21, leading=26, textColor=INK, spaceAfter=5),
    "lede": ParagraphStyle("lede", fontName=REG, fontSize=10.4, leading=15, textColor=INK2, spaceAfter=3),
    "links": ParagraphStyle("links", fontName=BOLD, fontSize=9.2, leading=13, textColor=ACCENT, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName=BOLD, fontSize=11.8, leading=15, textColor=INK, spaceBefore=9, spaceAfter=4,
                         keepWithNext=1),
    "body": ParagraphStyle("body", fontName=REG, fontSize=9.3, leading=13.4, textColor=INK, spaceAfter=5),
    "bullet": ParagraphStyle("bullet", fontName=REG, fontSize=9.3, leading=13.1, textColor=INK, leftIndent=13,
                             bulletIndent=2, spaceAfter=3.5),
    "caption": ParagraphStyle("caption", fontName=REG, fontSize=7.9, leading=10.6, textColor=INK2, spaceBefore=2,
                              spaceAfter=4),
    "stat_n": ParagraphStyle("stat_n", fontName=BOLD, fontSize=19, leading=22, textColor=ACCENT),
    "stat_l": ParagraphStyle("stat_l", fontName=REG, fontSize=8, leading=10.6, textColor=INK),
    "stat_b": ParagraphStyle("stat_b", fontName=REG, fontSize=7.6, leading=10, textColor=INK2, spaceBefore=3),
    "cell": ParagraphStyle("cell", fontName=REG, fontSize=8.4, leading=11, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName=BOLD, fontSize=8.4, leading=11, textColor=INK),
}
PAGE_W, PAGE_H = A4
MARGIN = 16 * mm
FRAME_W = PAGE_W - 2 * MARGIN


def link(url, text):
    return f'<a href="{url}" color="#2a78d6">{text}</a>'


class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(str(fn), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN,
                         bottomMargin=MARGIN + 4, title=TITLE, author="Flickr focal-length project",
                         subject="Two-page summary: predicting a photo's focal length from its pixels")
        frame = Frame(MARGIN, MARGIN + 4, FRAME_W, PAGE_H - 2 * MARGIN - 4, id="f", leftPadding=0, rightPadding=0,
                      topPadding=0, bottomPadding=0)
        self.addPageTemplates([PageTemplate("page", [frame], onPage=self._decorate)])

    def _decorate(self, c, d):
        c.saveState()
        c.setStrokeColor(RULE)
        c.setLineWidth(0.6)
        c.line(MARGIN, MARGIN - 2, PAGE_W - MARGIN, MARGIN - 2)
        c.setFont(REG, 7.6)
        c.setFillColor(MUTED)
        c.drawString(MARGIN, MARGIN - 11, "Project summary. Code, report and result files: github.com/saschabk/flickr-focal-length")
        c.drawRightString(PAGE_W - MARGIN, MARGIN - 11, f"Page {d.page} of 2")
        c.restoreState()


story = []


def H(text):
    story.append(Paragraph(text, S["h2"]))


def P(text):
    story.append(Paragraph(text, S["body"]))


def B(items, numbered=False):
    for i, it in enumerate(items, 1):
        story.append(Paragraph(it, S["bullet"], bulletText=f"{i}." if numbered else "\u2022"))


def figure(name, caption, width=FRAME_W):
    path = F / name
    w, h = PILImage.open(path).size
    story.append(KeepTogether([Image(str(path), width=width, height=width * h / w),
                               Paragraph(caption, S["caption"])]))


def stats(items):
    """A row of headline numbers: (number, what it is, what it is compared with)."""
    cells = [[Paragraph(n, S["stat_n"]), Paragraph(lab, S["stat_l"]), Paragraph(base, S["stat_b"])] for n, lab, base in items]
    row = []
    for i, c in enumerate(cells):  # a narrow empty column between tiles
        row += [c, ""] if i < len(cells) - 1 else [c]
    col = (FRAME_W - 3 * 4 * mm) / 4
    t = Table([row], colWidths=[col, 4 * mm] * 3 + [col])
    style = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 8),
             ("RIGHTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 7),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]
    for i in range(0, 7, 2):
        style += [("BACKGROUND", (i, 0), (i, 0), TINT), ("LINEBEFORE", (i, 0), (i, 0), 2.5, ACCENT)]
    t.setStyle(TableStyle(style))
    story.extend([t, Spacer(1, 4)])


def table(rows, widths):
    data = [[Paragraph(c, S["cellb"] if r == 0 or j == 0 else S["cell"]) for j, c in enumerate(row)] for r, row in enumerate(rows)]
    total = sum(widths)
    t = Table(data, colWidths=[FRAME_W * w / total for w in widths])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD_BG), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.5, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 5),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 5), ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5)]))
    story.append(t)


# ================================================================== page 1: question and answer
story.append(Paragraph("PROJECT SUMMARY", S["eyebrow"]))
story.append(Paragraph(TITLE, S["title"]))
story.append(Paragraph(
    "I trained a model to estimate the focal length a photo was taken at from its pixels alone, and tested whether the kind of "
    "photo (portrait, landscape, a mix of the two, or something else) predicts the lens. The data: "
    f"{FX['downloaded']:,} Creative Commons Flickr photos taken between 2000 and 2025.", S["lede"]))
story.append(Paragraph(f"{link(REPO, 'Code and results on GitHub')}   ·   {link(REPORT_URL, 'Full report (PDF, 30 pages)')}   ·   {link(SPACE, 'Try the demo')}", S["links"]))

stats([
    (f"{C['median_error_pct']:.1f}%", "typical focal-length error (median)",
     f"95% CI {C['median_error_pct_ci'][0]}–{C['median_error_pct_ci'][1]}%. Always guessing the median: {CONST:.0f}%"),
    (pc(C["range_accuracy"]), "right focal range (one of six)", f"From the photo's type alone: {pc(RB['type_only_range_accuracy'])}"),
    (pc(C["interval_80_coverage"]), "of the calibrated 80% ranges contain the true value", f"Before calibration: {pc(C['interval_80_coverage_raw'])}"),
    (pc(m["weighted_accuracy"]), f"photo-type accuracy on {gd['held_out']['n']} held-out hand labels",
     f"Zero-shot CLIP: {pc(cl['weighted_accuracy'])}"),
])

H("Why it is worth asking")
P(f"Focal length shapes how a photo looks, starting with how much of the scene it takes in. Cameras record it, "
  f"but the resized copies Flickr serves drop that record: only 103 of the {FX['downloaded']:,} images I downloaded still contained a "
  "focal length. A model that reads it from the pixels fills that gap. The same data also tests a rule of thumb that photographers "
  "repeat: wide lenses for landscapes, longer ones for portraits.")

H("What I found")
B([f"<b>Photographers do choose different lenses for different subjects, but loosely.</b> On interchangeable-lens cameras, portraits "
   f"have a median of {float(PT['median_mm']):.0f} mm and landscapes {float(LS['median_mm']):.0f} mm (35mm-equivalent), but their middle "
   f"halves overlap ({PT['IQR_mm']} and {LS['IQR_mm']} mm).",
   f"<b>So the type of photo barely predicts the lens.</b> Naming the most common focal range for a photo's type is right "
   f"{pc(RB['type_only_range_accuracy'])} of the time, against {pc(RB['majority_range_accuracy'])} for always guessing "
   f"\u201c{RB['majority_range']}\u201d. The gain, {TO['type_minus_majority'] * 100:+.1f} points (95% CI "
   f"{TO['type_minus_majority_ci'][0] * 100:+.1f} to {TO['type_minus_majority_ci'][1] * 100:+.1f}), could be zero.",
   f"<b>The pixels do.</b> A fine-tuned DINOv2 model names the right range {pc(C['range_accuracy'])} of the time and is typically "
   f"{C['median_error_pct']:.1f}% off the true focal length. It also says how sure it is: its 80% ranges hold the true value "
   f"{pc(C['interval_80_coverage'])} of the time."])
story.append(Spacer(1, 3))
figure("report_type_vs_pixels.png",
       f"Share of test photos given the right focal range, with 95% intervals. The {C['n']:,} test photos come from "
       f"{C['n_photographers']:,} photographers whose photos were never used for training or model choice.")

# ================================================================== page 2: method, problems, limits
H("How I did it")
B([f"<b>Built the target.</b> Converted camera data for {FX['with_f35']:,} photos to 35mm-equivalent focal length with rules and "
   f"lookup tables (lensfun, a sensor database, phone tables), then downloaded {FX['downloaded']:,} images.",
   f"<b>Defined and labeled photo types.</b> Wrote type rules that never use what a lens does (framing, blur, how wide the view "
   f"looks) and hand-labeled {gd['usable']:,} photos. A \u201cteacher\u201d trained on frozen CLIP and DINOv2 features labeled "
   "every other photo, and my own ConvNeXt type model learned from those labels.",
   "<b>Trained the focal-length model.</b> Fine-tuned DINOv2 ViT-B to output a probability distribution over 48 focal lengths "
   "from 8 to 2000 mm, giving an estimate, an 80% range calibrated by temperature scaling, and a confidence.",
   "<b>Evaluated it with care.</b> Split by photographer, keeping a person's several accounts together; paired person-level "
   "bootstrap intervals; methods chosen on validation photos and scored on test photos; the rule for adopting the larger "
   "model fixed before seeing its result; every subgroup claim retested on a second set of photographers."], numbered=True)
figure("report_focal_progress.png",
       f"Typical focal-length error of each model version on the same test photos, from {CONST:.1f}% for a constant guess "
       f"to {C['median_error_pct']:.1f}% for the final model.", width=FRAME_W * 0.8)

H("What went wrong, and what I changed")
B([f"<b>The automatic labeler was biased by the lens.</b> Zero-shot CLIP was right on {TL['clip']['wide']:.0%} of my "
   f"hand-labeled photos under 35 mm but {TL['clip']['tele']:.0%} at 135 mm or longer. Labels like that would have built the "
   "answer into the question, so hand labels and the teacher replaced them.",
   "<b>A camera rule mislabeled 3,633 photos.</b> Nikon Coolpix compacts were treated as phones and given 26 mm. A review "
   "caught it, and the model was the best evidence for the fix: the previous model was typically 37% away from the old "
   "values but 15% from the corrected ones.",
   "<b>Bigger images helped overall, not everywhere.</b> At 392 pixels the right range fell for short-telephoto photos "
   "and wide-angle portraits, on both test and validation photos. The report says so, and withdraws earlier claims that "
   "did not survive retesting."])

H("Limitations")
B([f"<b>The target is converted camera data.</b> Only {ex['n']} downloaded files still hold a 35mm value written by the "
   f"camera ({pc(ex['within_10pct'])} agree within 10%). A full check needs the Flickr API, and crops or digital zoom make "
   "some targets wrong.",
   f"<b>One person labeled the photo types.</b> A blind second pass of {LA['compared']} photos a week later agreed "
   f"{pc(LA['agreement'])} of the time (kappa {LA['kappa']:.2f}); nobody else has labeled them.",
   "<b>Long lenses are the weak spot,</b> and there the 80% ranges hold the true value less often than promised.",
   "<b>The test photos were scored for every model version.</b> Choosing on validation photos limits, but does not remove, "
   "the optimism that brings."])

H("Skills this project shows")
table([["Area", "In this project"],
       ["Data work", "Turned incomplete camera data into a 35mm-equivalent target with lookup tables and rules; found and fixed a rule that silently mislabeled 3,633 photos"],
       ["Labeling", "Wrote labeling rules that keep the answer out of the labels; measured the automatic labeler's bias and replaced it; "
                    "measured my own consistency"],
       ["Modeling", "Fine-tuned a vision transformer with a distribution output; teacher–student labeling; temperature calibration"],
       ["Evaluation", "Grouped splits by person, bootstrap intervals, a decision rule fixed in advance, results retested on new photographers"],
       ["Communication", "A 30-page report told as a story, uncertainty stated and weak results kept in; a public demo that runs in the browser"]],
      [1.25, 6])

H("What I would do next")
B(["<b>Ask a second person to label</b> a few hundred photos, to test whether the type definitions hold for others.",
   "<b>Check the 35mm conversion</b> against camera-written values from the Flickr API (the script is written, not run yet).",
   "<b>Add more data:</b> about 150K more photos with focal lengths are available, which would help most where photos are scarce, "
   "such as long lenses."])
story.append(Spacer(1, 6))
P("<font color='#52514e'><b>Built with</b> Python, PyTorch, timm (DINOv2, ConvNeXt), open_clip (CLIP ViT-L/14), scikit-learn, "
  "pandas, matplotlib, reportlab, Gradio and ONNX Runtime Web, on one NVIDIA RTX 3080 (10 GB).</font>")

Doc(OUT).build(story)
print(f"wrote {OUT}")

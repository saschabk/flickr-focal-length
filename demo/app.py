"""Focal-length demo: upload a photo, get its 35mm-equivalent focal length with an 80% range.

Uses the open model (models/focal_dino_open.pt), trained only on Flickr photos whose licences
allow sharing (CC BY, CC BY-SA, public domain), so it can be published. It runs on this computer
and listens only on 127.0.0.1; no share link is made. The online version of this demo is demo/web, which
runs the model in the visitor's browser; scripts/22_publish_hf.py publishes it with the weights.

Run:  python demo/app.py                        then open http://127.0.0.1:7860
      python demo/app.py --examples some/folder  (photos in the folder become clickable examples)
      python demo/app.py --model models/focal_dino.pt
      python demo/app.py --model release/model       (a folder with config.json + model.safetensors)
"""
import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage statistics sent to Gradio's servers

import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import FixedLocator, NullFormatter, NullLocator  # noqa: E402

from flickrfocal import paths, viz  # noqa: E402
from flickrfocal.estimate import FocalEstimate, error_pct, estimate, exif_focal  # noqa: E402
from flickrfocal.focal import BUCKET_LABELS, FOCAL_BUCKETS, is_standard_aspect  # noqa: E402
from flickrfocal.modeling import load_model, open_upright, predict_image  # noqa: E402

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp")
RANGE_NAMES = ["Ultra-wide", "Wide", "Standard", "Short tele", "Telephoto", "Super-tele"]
IN_RANGE, OUT_RANGE = viz.BUCKET_COLORS[2], "#cde2fb"  # blue 500 inside the 80% range, blue 100 outside
# The chart uses the report's light palette, so the page stays light even when the system is in dark mode.
LIGHT_MODE = """() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}"""
CSS = ".caption p { font-size: 0.85em; color: #52514e; margin-top: -0.5em; }"
REPO = "https://github.com/saschabk/flickr-focal-length"


def chart(e: FocalEstimate, camera_mm: float | None) -> Figure:
    """Probability of each focal length (calibrated), the 80% range in darker blue."""
    viz.setup()
    c = e.centers_log2
    h = c[1] - c[0]
    left, right = 2.0 ** (c - h / 2), 2.0 ** (c + h / 2)
    inside = (2.0 ** c >= e.lo) & (2.0 ** c <= e.hi)
    fig = Figure(figsize=(6.4, 2.7), dpi=120)
    ax = fig.subplots()
    ax.bar(left, e.probs, width=right - left, align="edge", linewidth=0,
           color=np.where(inside, IN_RANGE, OUT_RANGE))
    ax.set_xscale("log")
    ax.set_xlim(8, 2000)
    top = float(e.probs.max()) * 1.32
    ax.set_ylim(0, top)
    for _, lo, _ in FOCAL_BUCKETS[1:]:
        ax.axvline(lo, color=viz.GRID, lw=0.8, zorder=0)
    edges = [8] + [b[1] for b in FOCAL_BUCKETS[1:]] + [2000]
    for name, a, b in zip(RANGE_NAMES, edges[:-1], edges[1:]):
        ax.text((a * b) ** 0.5, top * 0.97, name, ha="center", va="top", fontsize=8.5, color=viz.MUTED)

    def mark(x, text, y, **line):
        ax.vlines(x, 0, top * 0.88, **line)  # stops below the range names
        right_side = x < 400
        ax.text(x * (1.04 if right_side else 0.96), top * y, text, ha="left" if right_side else "right",
                va="top", fontsize=9, color=line["color"])

    mark(e.mm, f"estimate {e.mm:.0f} mm", 0.88, color=viz.INK, lw=1.4)
    if camera_mm:
        mark(camera_mm, f"camera {camera_mm:.0f} mm", 0.76, color=viz.INK_2, lw=1.2, ls=(0, (3, 2)))
    ax.xaxis.set_major_locator(FixedLocator(viz.COMMON_MM))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Focal length, 35mm-equivalent (mm)")
    ax.yaxis.set_visible(False)
    ax.spines["left"].set_visible(False)
    fig.tight_layout()
    return fig


def summary(e: FocalEstimate, path: str, size: tuple[int, int]) -> str:
    six = e.ranges_calibrated
    j = int(six.argmax())
    lines = [f"## About {e.mm:.0f} mm",
             f"35mm-equivalent. **80% range: {e.lo:.0f} to {e.hi:.0f} mm.** "
             f"Most likely range: {BUCKET_LABELS[j]}, {six[j]:.0%} chance."]
    if e.confidence:
        lines.append(f"**{e.confidence.capitalize()}.** On validation photos where the model was this sure, "
                     f"it was typically {e.typical_error_pct:.0f}% off.")
    f, f35 = exif_focal(path)
    if f35:
        off = error_pct(e.mm, f35)
        where = "inside" if e.lo <= f35 <= e.hi else "outside"
        lines.append(f"Your camera recorded **{f35:.0f} mm** (35mm-equivalent): the estimate is {off:.0f}% off, "
                     f"and the camera's value is {where} the 80% range.")
    elif f:
        lines.append(f"Your camera recorded {f:.1f} mm but not the 35mm-equivalent, which depends on the "
                     "sensor size, so the two can't be compared directly.")
    if not is_standard_aspect(*size):
        lines.append("_This photo's shape doesn't match a camera sensor's, so it may be cropped. A cropped "
                     "photo looks longer than the focal length the camera recorded._")
    return "\n\n".join(lines)


def build(model, cfg, device, examples: list[str], stats: dict | None) -> gr.Blocks:
    def predict(path):
        if not path:
            return "Upload a photo to get an estimate.", None, None
        im = open_upright(path)
        probs, _ = predict_image(model, cfg, im, device)
        e = estimate(cfg, probs)
        six = e.ranges_calibrated
        _, f35 = exif_focal(path)
        return (summary(e, path, im.size), {name: float(p) for name, p in zip(BUCKET_LABELS, six)},
                chart(e, f35))

    intro = ("# How long was the lens?\n"
             "Upload a photo and a neural network estimates the focal length it was taken at, from the pixels "
             "alone (it doesn't read the photo's metadata). The answer is in 35mm-equivalent millimetres, the "
             "usual way to compare lenses across cameras: about 24 mm is wide, 50 mm normal, 200 mm telephoto.")
    about = (f"The model is DINOv2 ViT-B, fine-tuned on {cfg['n_train']:,} Flickr photos"
             + (" whose licences allow sharing (CC BY, CC BY-SA and public domain)" if cfg.get("open_licenses") else "")
             + ". It sees the whole frame, padded to a square, and outputs a probability for each focal length.")
    if stats:
        about += (f" On {stats['test_photos']:,} test photos by {stats['photographers']:,} photographers it never "
                  f"saw, it was typically {stats['median_error_pct']:.1f}% off, picked the right range "
                  f"{stats['range_accuracy']:.0%} of the time, and its 80% range held the true value "
                  f"{stats['interval_80_coverage']:.0%} of the time.")
    about += ("\n\nIt does worst on very long lenses and on photos that were cropped or digitally zoomed, which look "
              "longer than the focal length the camera recorded.\n\nUploaded photos are only used for the estimate "
              "and are deleted from the server within 20 minutes. Code, report and how the model was trained: "
              f"[github.com/saschabk/flickr-focal-length]({REPO}).")

    with gr.Blocks(title="How long was the lens?", delete_cache=(600, 600)) as demo:  # uploads gone within 20 min
        gr.Markdown(intro)
        with gr.Row():
            with gr.Column(scale=5):
                photo = gr.Image(type="filepath", label="Your photo", sources=["upload", "clipboard"], height=380)
                button = gr.Button("Estimate focal length", variant="primary")
            with gr.Column(scale=6):
                text = gr.Markdown("Upload a photo to get an estimate.")
                plot = gr.Plot(show_label=False)
                gr.Markdown("How likely each focal length is. Darker blue: the 80% range.",
                            elem_classes="caption")
                ranges = gr.Label(label="Chance of each range", num_top_classes=3)
        if examples:
            gr.Examples(examples, inputs=photo, outputs=[text, ranges, plot], fn=predict,
                        run_on_click=True, cache_examples=False, examples_per_page=12)
        with gr.Accordion("About the model", open=False):
            gr.Markdown(about)
        button.click(predict, photo, [text, ranges, plot])
        photo.upload(predict, photo, [text, ranges, plot])
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(paths.MODELS / "focal_dino_open.pt"),
                    help="a .pt checkpoint, or a folder with config.json + model.safetensors")
    ap.add_argument("--stats", default=str(paths.REPORTS / "open_model_comparison.json"),
                    help="test results shown under 'About the model' (scripts/21), if the file exists")
    ap.add_argument("--examples", help="folder of photos to show as clickable examples")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_model(args.model, device)
    if cfg.get("head") != "dist":
        raise SystemExit("The demo needs a range model (trained with --head dist and calibrated by step 13).")
    examples = sorted(str(p) for p in Path(args.examples).iterdir()
                      if p.suffix.lower() in IMAGE_TYPES) if args.examples else []
    stats_file = Path(args.stats)
    stats = None
    if stats_file.exists():
        s = json.loads(stats_file.read_text())
        stats = {**s["open" if cfg.get("open_licenses") else "main"],
                 "test_photos": s["test_photos"], "photographers": s["photographers"]}
    theme = gr.themes.Default(primary_hue="blue", font=["Segoe UI", "system-ui", "sans-serif"],
                              font_mono=["Consolas", "ui-monospace", "monospace"])
    # A Hugging Face Space sets GRADIO_SERVER_NAME=0.0.0.0; run locally, the demo listens on this computer only.
    build(model, cfg, device, examples, stats).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"), server_port=args.port, share=False,
        theme=theme, js=LIGHT_MODE, css=CSS,
        allowed_paths=[args.examples] if args.examples else None)


if __name__ == "__main__":
    main()

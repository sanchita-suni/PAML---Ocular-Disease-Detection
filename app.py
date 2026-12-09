"""
Gradio demo: dual-eye retinal disease screening (ODIR-5K).
Author: Sanchita Sunil

Run locally:  python app.py
"""

import html

import gradio as gr

from inference import CLASS_NAMES, CLASSES, gradcam, load_model, predict

DISCLAIMER = "Research demo, not a medical device, not for diagnosis."

HOW_IT_WORKS = """
**Input check.** Each upload is first checked to see whether it looks like a colour fundus photograph:
a bright circular field of view, dark corners, and a red/orange retina. If it doesn't, the app shows
a message instead of a prediction.

**Preprocessing.** Each image is cropped to the fundus circle and resized. The right eye is mirrored
so that both eyes share the same anatomical layout.

**Backbone.** Both eyes go through the same ConvNeXt network (shared weights), which produces a grid of
spatial feature vectors for each eye.

**Cross-eye fusion.** Each eye's feature grid is pooled into one vector, and the two vectors are
concatenated and passed to a small classification head, so the prediction uses both eyes together.
A spatial cross-attention variant (each position in one eye attending to the other eye) was also
trained, but it did no better on the validation split, so the simpler model is the one deployed.

**Multi-label output.** The model gives an independent probability for each of the 8 ODIR-5K categories.
Each category has its own decision threshold, tuned on the validation split. The test split was used
only once, for the final numbers.

**Heatmaps.** Grad-CAM on the last ConvNeXt stage shows which regions pushed the top predicted class
up. It shows where the model looked, not a validated lesion map.
"""


def _bar_row(code, p, t, detected):
    name = html.escape(CLASS_NAMES[code])
    pct, tpct = round(100 * p), round(100 * t)
    color = "#b4231f" if detected else "#5b6b7a"
    status = (
        '<strong style="color:#b4231f">Above threshold</strong>' if detected else '<span style="color:#45525e">Below threshold</span>'
    )
    return f"""
    <div style="margin:10px 0">
      <div style="display:flex;justify-content:space-between;gap:8px;font-size:0.95rem">
        <span style="color:#1f2933"><strong style="color:inherit">{name}</strong> ({code})</span>
        <span style="color:#1f2933">{pct}% · threshold {tpct}% · {status}</span>
      </div>
      <div aria-hidden="true" style="position:relative;height:14px;background:#e6e9ed;border-radius:7px;margin-top:4px">
        <div style="width:{max(pct, 1)}%;height:100%;background:{color};border-radius:7px"></div>
        <div title="threshold" style="position:absolute;left:{tpct}%;top:-3px;width:2px;height:20px;background:#111"></div>
      </div>
    </div>"""


def _summary(out):
    diseases = [c for c in out["detected"] if c != "N"]
    if diseases:
        names = ", ".join(html.escape(CLASS_NAMES[c]) for c in diseases)
        extra = " (Normal is also above its threshold, so this result is ambiguous)" if out["labels"]["N"] else ""
        return f'<p style="font-size:1.15rem;margin:0 0 6px;color:#1f2933">Predicted condition(s): <strong style="color:inherit">{names}</strong>{extra}</p>'
    if out["labels"]["N"]:
        return '<p style="font-size:1.15rem;margin:0 0 6px;color:#1f2933">Result: <strong style="color:inherit">Normal</strong>. Only the Normal class is above its threshold.</p>'
    return (
        '<p style="font-size:1.15rem;margin:0 0 6px;color:#1f2933">Result: <strong style="color:inherit">Normal</strong>. '
        "No disease class is above its threshold.</p>"
    )


def _rejection_html(reasons):
    items = "".join(
        f"<li style='color:#3b0d0c'><strong style='color:inherit'>{eye.capitalize()} image:</strong> {html.escape('; '.join(why))}</li>" for eye, why in reasons.items()
    )
    return f"""
    <div role="alert" style="font-family:system-ui,sans-serif;padding:12px 14px;background:#fdecea;border-left:5px solid #b4231f;color:#3b0d0c">
      <p style="font-size:1.1rem;margin:0 0 6px;color:#3b0d0c"><strong style="color:inherit">No prediction: this doesn't look like a retinal fundus photograph.</strong></p>
      <ul style="margin:0 0 6px 18px;color:#3b0d0c">{items}</ul>
      <p style="margin:0;color:#3b0d0c">Please upload colour fundus photos of the left and right eye. This check is a simple heuristic and can be wrong.</p>
    </div>"""


def run(left, right):
    if left is None or right is None:
        raise gr.Error("Please upload both a left-eye and a right-eye fundus image.")
    out = predict(left, right)
    if out["rejected"]:
        return _rejection_html(out["reasons"]), None, None, ""
    p, t, y = out["probabilities"], out["thresholds"], out["labels"]

    # Grad-CAM target: the most likely detected disease; else the most likely class overall.
    diseases = [c for c in out["detected"] if c != "N"]
    target = diseases[0] if diseases else max(CLASSES, key=lambda c: p[c])
    left_cam, right_cam = gradcam(left, right, target)

    rows = "".join(_bar_row(c, p[c], t[c], bool(y[c])) for c in sorted(CLASSES, key=lambda c: -p[c]))
    report = f"""
    <div style="font-family:system-ui,sans-serif;line-height:1.4;background:#ffffff;color:#1f2933;padding:14px 16px;border-radius:8px">
      {_summary(out)}
      <p style="margin:0 0 8px;color:#45525e;font-size:0.9rem">
        Bars show the model's probability for each class. The black tick marks that class's decision threshold.
      </p>
      {rows}
      <p style="margin-top:12px;padding:8px 10px;background:#fff4e5;border-left:4px solid #b26a00;color:#3d2600">
        <strong style="color:inherit">{DISCLAIMER}</strong>
      </p>
    </div>"""
    cam_label = f"Grad-CAM heatmaps for: {CLASS_NAMES[target]} ({target})"
    return report, left_cam, right_cam, cam_label


with gr.Blocks(title="Dual-Eye Retinal Disease Screening (ODIR-5K)") as demo:
    gr.Markdown(
        "# Dual-Eye Retinal Disease Screening\n"
        "Multi-label classification of 8 ODIR-5K categories from a **pair** of fundus photographs. "
        "By Sanchita Sunil."
    )
    gr.HTML(
        f'<div role="note" style="padding:10px 12px;background:#fff4e5;border-left:5px solid #b26a00;'
        f'color:#3d2600;font-size:1.05rem"><span style="color:#3d2600"><strong style="color:inherit">⚠ {DISCLAIMER}</strong> Outputs may be wrong and must not '
        f"guide any clinical decision.</span></div>"
    )
    with gr.Row():
        left_in = gr.Image(type="pil", label="Left eye fundus image", sources=["upload", "clipboard"])
        right_in = gr.Image(type="pil", label="Right eye fundus image", sources=["upload", "clipboard"])
    with gr.Row():
        btn = gr.Button("Analyse", variant="primary")
        gr.ClearButton([left_in, right_in], value="Clear")
    gr.Markdown("On a CPU, analysis takes a few seconds.")

    report = gr.HTML(label="Predictions")
    cam_title = gr.Markdown()
    with gr.Row():
        left_cam = gr.Image(label="Left eye: Grad-CAM", interactive=False)
        right_cam = gr.Image(label="Right eye: Grad-CAM", interactive=False)

    with gr.Accordion("How it works", open=True):
        gr.Markdown(HOW_IT_WORKS)

    btn.click(run, inputs=[left_in, right_in], outputs=[report, left_cam, right_cam, cam_title])

if __name__ == "__main__":
    load_model()  # load the weights (and download them if needed) before the first request
    demo.queue(max_size=8).launch()

"""Printable HTML report for one analysis (the browser's "Print → Save as PDF" makes a PDF).

Contents: disclaimer (top and bottom), date, file, model run, the image the model saw, the full
Grad-CAM overlay for the top label (nothing hidden), the labels at or above their threshold, and
every label's model score and validation-tuned threshold. Labels with fewer than 5 validation
images are marked as less certain. No interpretation, no treatment advice. Fits 1 to 2 A4 pages.
"""
from __future__ import annotations

import base64
import html
import io

from .settings import DISCLAIMER

LOW = "Fewer than 5 validation images, so this score is less certain."


def _img(png: bytes | None, alt: str) -> str:
    if not png:
        return '<div class="noimg">Image not available</div>'
    return f'<img src="data:image/png;base64,{base64.b64encode(png).decode()}" alt="{html.escape(alt)}">'


BELOW_NOTE = ("This score is below its threshold. Colours"
              " are scaled within each image, so bright areas here may reflect a very small effect.")


def render(analysis: dict, model_status: dict, image_png: bytes | None,
           gradcam: tuple[str, bytes] | None = None) -> str:
    e = html.escape
    res = sorted(analysis["results"], key=lambda r: -r["score"])
    above = [r for r in res if r["above_threshold"]]
    kinds = {l["code"]: l.get("threshold_kind") for l in model_status.get("labels") or []}

    def rare(code: str) -> bool:
        return kinds.get(code) not in (None, "per_label")

    def mark(code: str) -> str:
        return '<sup title="less certain">†</sup>' if rare(code) else ""

    any_rare = any(rare(r["code"]) for r in res)
    smoke = ('<p class="smoke">SMOKE-TEST MODEL: pipeline check only. These scores are meaningless.</p>'
             if analysis.get("smoke") else "")
    final = model_status.get("is_frozen_final") and model_status.get("run_id") == analysis["run_id"]
    model_line = e(analysis["run_id"]) + (" (frozen final model)" if final else "" if analysis.get("smoke")
                                          else " (interim model: chosen on validation results before the final model was fixed)")

    def bar(r: dict) -> str:
        return (f'<span class="bar"><span class="fill{" hit" if r["above_threshold"] else ""}" style="width:{max(r["score"] * 100, 0.8):.1f}%"></span>'
                f'<span class="tick" style="left:{r["threshold"] * 100:.1f}%"></span></span>')

    above_rows = "\n".join(
        f'<tr><td class="code">{e(r["code"])}{mark(r["code"])}</td><td>{e(r["name"])}</td><td class="n">{r["score"]:.3f}</td>'
        f'<td class="n">{r["threshold"]:.2f}</td><td class="barcell">{bar(r)}</td></tr>' for r in above)
    above_block = (f'<table class="above"><thead><tr><th>Code</th><th>Label</th><th class="n">Score</th><th class="n">Threshold</th>'
                   f'<th>Score and threshold (tick)</th></tr></thead><tbody>{above_rows}</tbody></table>' if above else
                   '<p class="none"><strong>No label reached its threshold.</strong> That does not mean the eye is healthy.</p>')

    half = (len(res) + 1) // 2

    def all_table(rows: list[dict]) -> str:
        body = "\n".join(
            f'<tr{" class=hit" if r["above_threshold"] else ""}><td class="code">{e(r["code"])}{mark(r["code"])}</td>'
            f'<td class="name">{e(r["name"])}</td><td class="n">{r["score"]:.3f}</td><td class="n">{r["threshold"]:.2f}</td></tr>'
            for r in rows)
        return (f'<table class="all"><thead><tr><th>Code</th><th>Label</th><th class="n">Score</th><th class="n">Thr.</th></tr></thead>'
                f'<tbody>{body}</tbody></table>')

    if gradcam:
        code, png = gradcam
        r = next(x for x in res if x["code"] == code)
        cam_fig = (f'<figure>{_img(png, f"Grad-CAM for {code}")}<figcaption>Grad-CAM for <b>{e(code)}</b> ({e(r["name"])}), '
                   f'model score {r["score"]:.3f}. Full map, nothing hidden. Red: regions that raised this score most. '
                   f'It does not mark lesions.{"" if r["above_threshold"] else " " + BELOW_NOTE}</figcaption></figure>')
    else:
        cam_fig = '<figure><div class="noimg">Grad-CAM not available for this analysis</div><figcaption>&nbsp;</figcaption></figure>'

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>RetinaCare report {e(analysis['id'])}</title><link rel="icon" type="image/svg+xml" href="/favicon-v1.svg"><link rel="icon" type="image/png" sizes="32x32" href="/favicon-v1.png">
<style>
 @page {{ size: A4; margin: 13mm 14mm; }}
 * {{ box-sizing: border-box; }}
 body {{ font-family: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif; color: #121a28; max-width: 780px; margin: 24px auto;
        padding: 0 16px; font-size: 12px; line-height: 1.45; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
 header {{ display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #121a28; padding-bottom: 8px; }}
 header h1 {{ font-size: 20px; margin: 0; letter-spacing: -0.01em; }}
 header .brand {{ font-size: 11px; text-transform: uppercase; letter-spacing: .14em; color: #974c12; font-weight: 700; }}
 header .id {{ text-align: right; font-size: 11px; color: #434e62; }}
 .disclaimer {{ border: 1.5px solid #121a28; background: #f7f5f0; padding: 7px 10px; font-weight: 600; margin: 10px 0; }}
 .smoke {{ background: #b42318; color: white; padding: 8px 12px; font-weight: 700; }}
 dl.meta {{ display: grid; grid-template-columns: 70px 1fr 80px 1fr; gap: 3px 10px; margin: 10px 0 12px; }}
 dl.meta dt {{ color: #5a667b; }} dl.meta dd {{ margin: 0; }}
 .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; max-width: 600px; }}
 figure {{ margin: 0; }}
 figure img, .noimg {{ width: 100%; aspect-ratio: 1; background: #060708; border-radius: 6px; display: block; object-fit: contain; }}
 .noimg {{ color: #a3adbd; display: flex; align-items: center; justify-content: center; }}
 figcaption {{ font-size: 10.5px; color: #434e62; margin-top: 4px; }}
 h2 {{ font-size: 13.5px; margin: 14px 0 6px; }}
 table {{ border-collapse: collapse; width: 100%; }}
 th {{ text-align: left; font-weight: 600; color: #5a667b; font-size: 10.5px; border-bottom: 1px solid #c9d0db; padding: 3px 5px; }}
 td {{ border-bottom: 1px solid #e4e8ee; padding: 3px 5px; vertical-align: middle; }}
 .n {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
 .code {{ font-weight: 600; white-space: nowrap; }}
 table.above td {{ padding: 5px; font-size: 12.5px; }}
 .barcell {{ width: 34%; }}
 .bar {{ position: relative; display: block; height: 7px; background: #e4e8ee; border-radius: 4px; }}
 .fill {{ position: absolute; left: 0; top: 0; bottom: 0; background: #7b879b; border-radius: 4px; }}
 .fill.hit {{ background: #c06214; }}
 .tick {{ position: absolute; top: -3px; width: 2px; height: 13px; background: #0a101b; }}
 .none {{ border-left: 3px solid #a3adbd; padding-left: 8px; }}
 .cols {{ display: grid; grid-template-columns: 1fr 1fr; gap: 0 16px; }}
 table.all {{ font-size: 10.5px; }}
 table.all td {{ padding: 2px 4px; }}
 table.all .name {{ color: #2f394b; }}
 tr.hit td {{ font-weight: 700; background: #fdf5ea; }}
 .notes {{ font-size: 10.5px; color: #434e62; margin-top: 8px; }}
 sup {{ color: #974c12; font-weight: 700; }}
 @media print {{ body {{ margin: 0; max-width: none; padding: 0; }} .noprint {{ display: none; }} .allscores {{ break-inside: avoid; }} }}
 .noprint button {{ font: inherit; padding: 8px 14px; border-radius: 6px; border: 0; background: #ec943a; color: #0a101b; font-weight: 600; cursor: pointer; }}
</style></head><body>
<header><div><div class="brand">RetinaCare</div><h1>Retinal image analysis report</h1></div>
<div class="id">Analysis {e(analysis['id'])}<br>{e(analysis['created'])}</div></header>
<p class="disclaimer">{e(DISCLAIMER)} Outputs are model scores, not findings. No treatment advice is given.</p>
{smoke}
<dl class="meta">
<dt>File</dt><dd>{e(analysis['filename'])}</dd><dt>Model</dt><dd>{model_line}</dd>
<dt>Date</dt><dd>{e(analysis['created'])}</dd><dt>Thresholds</dt><dd>tuned on the validation split ({e(model_status.get('threshold_rule') or 'see model page')})</dd>
</dl>
<div class="images">
<figure>{_img(image_png, "fundus image")}<figcaption>Image as given to the model (centre crop, 224 × 224).</figcaption></figure>
{cam_fig}
</div>
<h2>Labels at or above their threshold</h2>
{above_block}
<section class="allscores">
<h2>All {len(res)} model scores, highest first</h2>
<div class="cols">{all_table(res[:half])}{all_table(res[half:])}</div>
<p class="notes">A model score is the network's sigmoid output for one label. It is not a probability of disease and has not been
clinically validated. Highlighted rows are at or above the label's threshold.{' † ' + LOW if any_rare else ''}
Label names: Pachade et al. (2021), RFMiD, Data 6(2):14.</p>
</section>
<p class="disclaimer">{e(DISCLAIMER)}</p>
<p class="noprint"><button onclick="window.print()">Print / save as PDF</button></p>
</body></html>"""


def png_of(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

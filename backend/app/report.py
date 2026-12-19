"""Printable HTML report for one analysis (the browser's "Print → Save as PDF" makes a PDF).

Contents: disclaimer, date, model run, the image the model saw, every label's model score and
validation-tuned threshold, and the labels whose score is at or above the threshold. No
interpretation, no treatment advice.
"""
from __future__ import annotations

import base64
import html
import io

from .settings import DISCLAIMER


def render(analysis: dict, model_status: dict, image_png: bytes | None) -> str:
    e = html.escape
    res = sorted(analysis["results"], key=lambda r: -r["score"])
    above = [r for r in res if r["above_threshold"]]
    img = (f'<img src="data:image/png;base64,{base64.b64encode(image_png).decode()}" alt="fundus image" '
           f'width="224" height="224">' if image_png else "<p>(image not available)</p>")
    rows = "\n".join(
        f"<tr{' class=hit' if r['above_threshold'] else ''}><td>{e(r['code'])}</td><td>{e(r['name'])}</td>"
        f"<td>{r['score']:.3f}</td><td>{r['threshold']:.2f}</td><td>{'yes' if r['above_threshold'] else 'no'}</td></tr>"
        for r in res)
    smoke = ('<p class="smoke">SMOKE-TEST MODEL: pipeline check only. These scores are meaningless.</p>'
             if analysis.get("smoke") else "")
    above_txt = ", ".join(f"{e(r['code'])} ({e(r['name'])})" for r in above) or "none"
    model_line = (f"{e(analysis['run_id'])}"
                  + (" (frozen final model)" if model_status.get("is_frozen_final")
                     and model_status.get("run_id") == analysis["run_id"]
                     else "" if analysis.get("smoke")
                     else " (interim model: chosen on validation results before the final model was fixed)"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>RetinaCare report {e(analysis['id'])}</title>
<style>
 body {{ font-family: system-ui, sans-serif; color: #191919; max-width: 800px; margin: 24px auto; padding: 0 16px; }}
 .disclaimer {{ border: 2px solid #b42318; color: #b42318; padding: 8px 12px; font-weight: 600; }}
 .smoke {{ background: #b42318; color: white; padding: 8px 12px; font-weight: 700; }}
 table {{ border-collapse: collapse; width: 100%; font-size: 13px; }}
 th, td {{ border-bottom: 1px solid #ddd; padding: 4px 6px; text-align: left; }}
 tr.hit td {{ font-weight: 600; }}
 .meta td {{ border: none; padding: 2px 8px 2px 0; }}
 @media print {{ .noprint {{ display: none; }} }}
</style></head><body>
<p class="disclaimer">{e(DISCLAIMER)} Outputs are model scores, not findings.</p>
{smoke}
<h1>RetinaCare analysis report</h1>
<table class="meta">
<tr><td>Analysis id</td><td>{e(analysis['id'])}</td></tr>
<tr><td>Date</td><td>{e(analysis['created'])}</td></tr>
<tr><td>File</td><td>{e(analysis['filename'])}</td></tr>
<tr><td>Model</td><td>{model_line}</td></tr>
<tr><td>Thresholds</td><td>tuned on the validation split ({e(model_status.get('threshold_rule') or 'see model page')})</td></tr>
</table>
<h2>Image as given to the model (centre crop, 224 × 224)</h2>
{img}
<h2>Labels at or above their threshold</h2>
<p>{above_txt}</p>
<h2>All model scores</h2>
<table><thead><tr><th>Code</th><th>Label (RFMiD paper)</th><th>Model score</th><th>Threshold</th><th>At or above</th></tr></thead>
<tbody>
{rows}
</tbody></table>
<p>A model score is the sigmoid output of the network for one label. It is not a probability of
disease and has not been clinically validated. Label names: Pachade et al. (2021), RFMiD, Data 6(2):14.</p>
<p class="disclaimer">{e(DISCLAIMER)}</p>
<p class="noprint"><button onclick="window.print()">Print / save as PDF</button></p>
</body></html>"""


def png_of(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()

"""One self-contained HTML page: verdict in plain words, facts, animation, figures and tables."""

from __future__ import annotations

import base64
import io
import json
import re
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import QuadMesh
from PIL import Image

from .. import __version__
from ..core import Verdict
from . import style as st

FACTS = {
    "g_mag": ("G magnitude", "{:.2f}"),
    "bp_rp": ("BP − RP colour", "{:.2f} mag"),
    "period": ("Period", "{:.6g} days"),
    "distance": ("Distance", "{:,.0f} pc"),
    "parallax": ("Parallax", "{:.3f} mas"),
    "ra": ("Right ascension", "{:.5f}°"),
    "dec": ("Declination", "{:+.5f}°"),
}
MIME = {".gif": "image/gif", ".mp4": "video/mp4", ".png": "image/png"}


def write_report(
    path,
    figures: dict,
    info: dict,
    verdict: Verdict,
    tables: dict | None = None,
    animation=None,
) -> Path:
    """Write one HTML file that opens offline, in light or dark mode.

    ``figures`` maps headings to matplotlib figures. They are stored as vector graphics, and
    pointing at a VariXP panel shows its values. ``tables`` maps headings to data frames, and
    ``animation`` is the path of a GIF or MP4, which is copied into the page.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    source = info.get("source_id")
    title = f"Gaia DR4 {source}" if source is not None else "VariXP report"
    if info.get("name"):
        title = f"{info['name']} ({title})" if source is not None else str(info["name"])
    sections = [_animation(animation)] if animation else []
    sections += [_figure(i, name, fig) for i, (name, fig) in enumerate(figures.items())]
    sections += [_table(name, table) for name, table in (tables or {}).items()]
    page = _PAGE.format(
        title=escape(title),
        style=_STYLE + _theme(),
        verdict=_verdict(verdict),
        facts=_facts(info),
        body="\n".join(sections),
        script=_SCRIPT,
        version=escape(__version__),
    )
    path.write_text(page, encoding="utf-8")
    return path


# ------------------------------------------------------------------------- words and facts


def _shuffles(verdict: Verdict) -> str:
    null = np.asarray(verdict.null_gains, float)
    n, beaten = len(null), int((null < verdict.gain).sum())
    if not n:
        return "No shuffled trials were run."
    return (
        f"It scored higher than {beaten} of {n} trials in which the observing times were shuffled."
    )


def plain_words(verdict: Verdict) -> tuple[str, str]:
    """The verdict as a heading and a short paragraph for someone new to the method."""
    seen = f"The test used {verdict.n_transits} transits, in {verdict.n_visits} separate visits."
    if verdict.supported:
        head = "The colour of this star changes"
        test = (
            "A model with changing colour predicts visits it has not seen better than a model "
            "that changes only in brightness."
        )
    elif verdict.gain > 0:
        head = "These data do not show a change of colour"
        test = (
            "A model with changing colour predicts unseen visits slightly better, but not by "
            "enough to rule out chance or an instrument effect."
        )
    else:
        head = "These data do not show a change of colour"
        test = (
            "A model with changing colour does not predict unseen visits better than a model "
            "that changes only in brightness."
        )
    stable = (
        ""
        if verdict.stable
        else " The result depends on one detector configuration, so treat it with care."
    )
    if not verdict.supported:
        stable = " Colour differences in the figures below are not established."
    return head, f"{test} {_shuffles(verdict)} {seen}{stable}"


def _verdict(verdict: Verdict) -> str:
    head, text = plain_words(verdict)
    state, mark = ("good", "✓") if verdict.supported else ("bad", "✕")
    numbers = (
        f"Held-out gain {st.signed(verdict.gain)} per sample, p = {st.number(verdict.p_value)}, "
        f"{verdict.n_wavelength} wavelength term{'s' * (verdict.n_wavelength != 1)}"
    )
    notes = "".join(f"<li>{escape(w)}</li>" for w in verdict.warnings)
    return (
        f'<section class="verdict {state}"><h2><span aria-hidden="true">{mark}</span> {head}</h2>'
        f'<p>{escape(text)}</p><p class="quiet">{escape(numbers)}</p>'
        + (f"<ul>{notes}</ul>" if notes else "")
        + "</section>"
    )


def _facts(info: dict) -> str:
    items = []
    for key, value in info.items():
        if key in ("source_id", "name") or value is None or isinstance(value, (dict, list, tuple)):
            continue
        number = isinstance(value, (int, float, np.number)) and not isinstance(value, bool)
        if number and not np.isfinite(value):
            continue
        name, form = FACTS.get(key, (key.replace("_", " ").capitalize(), "{:.6g}"))
        text = form.format(value) if number else str(value)
        items.append(f"<div><dt>{escape(name)}</dt><dd>{escape(text)}</dd></div>")
    return f"<dl>{''.join(items)}</dl>" if items else ""


# --------------------------------------------------------------------- animation and tables


def _data_uri(content: bytes, suffix: str) -> str:
    return f"data:{MIME[suffix]};base64,{base64.b64encode(content).decode()}"


def _animation(path) -> str:
    path = Path(path)
    suffix = path.suffix.lower()
    movie = _data_uri(path.read_bytes(), suffix)
    if suffix == ".mp4":
        tag = f'<video src="{movie}" controls loop muted playsinline></video>'
    else:
        with Image.open(path) as image:
            image.seek(image.n_frames // 4)
            still = io.BytesIO()
            image.convert("RGB").save(still, "PNG")
        tag = (
            '<picture><source media="(prefers-reduced-motion: reduce)" '
            f'srcset="{_data_uri(still.getvalue(), ".png")}">'
            f'<img src="{movie}" alt="Animation: the calibrated spectrum changing with time, '
            'beside the light curves"></picture>'
        )
    return f'<section class="card"><h2>The spectrum through time</h2>{tag}</section>'


def _table(name: str, table) -> str:
    frame = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    count = f" ({len(frame)} rows)" if len(frame) > 20 else ""
    html = frame.to_html(index=False, border=0, na_rep="", float_format=lambda v: f"{v:.5g}")
    return (
        f'<section class="card"><details><summary>{escape(name)}{count}</summary>'
        f'<div class="scroll">{html}</div></details></section>'
    )


# --------------------------------------------------------------------------------- figures


def _figure(index: int, name: str, fig) -> str:
    data = json.dumps(_readouts(fig), allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    width = round(fig.get_figwidth() * 96)
    return (
        f'<section class="card"><h2>{escape(name)}</h2><div class="wide">'
        f'<figure tabindex="0" style="max-width:{width}px;--full:{width}px" '
        f'aria-label="{escape(name)}. '
        f'Arrow keys read values.">{_svg(fig, f"f{index}-")}'
        '<i class="hair" hidden></i><div class="tip" role="status" hidden></div>'
        f'<script type="application/json">{data}</script></figure></div></section>'
    )


def _svg(fig, prefix: str) -> str:
    """Inline SVG whose house colours follow the page theme and whose ids are unique."""
    buffer = io.StringIO()
    blank = dict.fromkeys(("Creator", "Date", "Format", "Type"))
    with st.style():
        fig.savefig(buffer, format="svg", metadata=blank, dpi=150)
    svg = buffer.getvalue()
    svg = svg[svg.index("<svg") :]
    svg = re.sub(r' xmlns(:\w+)?="[^"]*"', "", svg)
    svg = re.sub(r'\bid="', f'id="{prefix}', svg)
    svg = re.sub(r"url\(#", f"url(#{prefix}", svg)
    svg = re.sub(r'href="#', f'href="#{prefix}', svg)
    svg = re.sub(r'(<svg[^>]*?) width="[^"]*"', r"\1", svg, count=1)
    svg = re.sub(r'(<svg[^>]*?) height="[^"]*"', r'\1 aria-hidden="true"', svg, count=1)
    for color in st.DARK:
        svg = svg.replace(f": {color}", f": var(--{color[1:]})")
    return svg


def _theme() -> str:
    light = "".join(f"--{c[1:]}:{c};" for c in st.DARK)
    dark = "".join(f"--{c[1:]}:{d};" for c, d in st.DARK.items())
    return (
        f":root{{{light}}}@media(prefers-color-scheme:dark){{:root{{{dark}}}}}"
        f"@media print{{:root{{{light}}}}}"
    )


def _rounded(values) -> list:
    return [float(f"{v:.5g}") if np.isfinite(v) else None for v in np.ravel(values)]


def _line_data(line, label: str) -> dict:
    x, y = (np.asarray(v, float) for v in line._varixp_data or line.get_data())
    points = line.get_linestyle() == "None"
    if not points and len(x) > 1200:
        x, y = x[:: len(x) // 600], y[:: len(x) // 600]
    color = line.get_color() if isinstance(line.get_color(), str) else st.INK
    return {
        "label": label,
        "color": color.lower().lstrip("#") if color.lower() in st.DARK else "",
        "points": points,
        "x": [round(float(v), 5) for v in x],
        "y": _rounded(y),
    }


def _readouts(fig) -> list[dict]:
    """Where each panel sits and the values it can show, for the page's readout."""
    out = []
    for ax in fig.axes:
        known = [(a, a._varixp_hover) for a in ax.get_children() if hasattr(a, "_varixp_hover")]
        if not known or not ax.get_visible():
            continue
        box = ax.get_position()
        panel = {
            "box": [box.x0, 1 - box.y1, box.width, box.height],
            "xlim": [float(v) for v in ax.get_xlim()],
            "ylim": [float(v) for v in ax.get_ylim()],
            "x": ax.get_xlabel(),
            "date": ax.get_xlabel().startswith("Date"),
            "series": [_line_data(a, label) for a, label in known if not isinstance(a, QuadMesh)],
        }
        for artist, label in known:
            if isinstance(artist, QuadMesh):
                x, y, z = artist._varixp_grid
                panel["map"] = {
                    "label": label,
                    "x": [round(float(v), 4) for v in x],
                    "y": [round(float(v), 1) for v in y],
                    "z": [[round(float(v), 2) for v in row] for row in z],
                }
        out.append(panel)
    return out


_STYLE = """
:root{color-scheme:light dark;--page:#f9f9f9;--good:#006c10;--bad:#b32a2b}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--good:#53c556;--bad:#eb6263}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--191919);
 font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main,header,footer{max-width:1180px;margin:auto;padding:0 20px}
header{padding-top:32px}h1{font-size:28px;margin:0 0 16px}h2{font-size:18px;margin:0 0 12px}
.verdict,.card{background:var(--ffffff);border:1px solid var(--e7e7e7);border-radius:8px;
 padding:20px 24px;margin:0 0 20px}
.verdict{border-left:5px solid var(--good)}.verdict.bad{border-left-color:var(--bad)}
.verdict h2{font-size:22px}.verdict h2 span{color:var(--good)}.verdict.bad h2 span{color:var(--bad)}
.verdict p{margin:0 0 8px;max-width:75ch}.quiet,footer,dt{color:var(--666666)}
.verdict ul{margin:8px 0 0;padding-left:20px}
dl{display:flex;flex-wrap:wrap;gap:12px 36px;margin:0 0 24px}dt{font-size:13px}
dd{margin:0;font-size:20px;font-weight:600}
figure{position:relative;margin:0 auto}figure:focus-visible{outline:2px solid var(--257de0)}
svg,img,video{display:block;width:100%;height:auto}img,video{max-width:960px;margin:auto}
.hair{position:absolute;width:1px;background:var(--666666);pointer-events:none}
.tip{position:absolute;z-index:2;pointer-events:none;background:var(--ffffff);
 border:1px solid var(--c2c2c2);border-radius:6px;padding:6px 10px;font-size:13px;
 white-space:nowrap;box-shadow:0 2px 8px rgba(0,0,0,.15)}
.tip[hidden],.hair[hidden]{display:none}.tip div{display:flex;align-items:center;gap:8px}
.tip s{width:14px;height:3px;border-radius:2px}.tip span{color:var(--666666)}
summary{cursor:pointer;font-weight:600}.scroll{overflow:auto;max-height:480px;margin-top:12px}
table{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}
th,td{padding:4px 12px 4px 0;text-align:right;border-bottom:1px solid var(--e7e7e7);
 white-space:nowrap}
th{position:sticky;top:0;background:var(--ffffff)}footer{padding-bottom:32px;font-size:13px}
@media(max-width:760px){.wide{overflow-x:auto}.wide figure{min-width:min(700px,var(--full))}
 .verdict,.card{padding:16px}main,header,footer{padding:0 12px}}
@media print{.card{break-inside:avoid}}
"""

_SCRIPT = """
const fmt=v=>v==null?'':Number(v.toPrecision(4)).toString().replace('-','\\u2212');
const nearest=(a,v)=>{let k=0;
 for(let i=1;i<a.length;i++)if(Math.abs(a[i]-v)<Math.abs(a[k]-v))k=i;return k};
document.querySelectorAll('figure').forEach(f=>{
 const panels=JSON.parse(f.querySelector('script').textContent),tip=f.querySelector('.tip'),
  hair=f.querySelector('.hair');let cur=0,at=.5;
 if(!panels.length){f.removeAttribute('tabindex');return}
 const row=(value,label,color)=>{const d=document.createElement('div');
  if(color){const s=document.createElement('s');s.style.background=`var(--${color})`;d.append(s)}
  const b=document.createElement('b');b.textContent=value;d.append(b);
  const l=document.createElement('span');l.textContent=label;d.append(l);tip.append(d)};
 const hide=()=>{tip.hidden=hair.hidden=true};
 const show=(p,u,w)=>{const [x0,y0,bw,bh]=p.box,W=f.clientWidth,H=f.clientHeight;
  const x=p.xlim[0]+u*(p.xlim[1]-p.xlim[0]),y=p.ylim[1]+w*(p.ylim[0]-p.ylim[1]);
  tip.textContent='';
  row(p.date?new Date(x*864e5).toISOString().slice(0,10):fmt(x),p.date?'':p.x);
  for(const s of p.series){if(!s.x.length)continue;const k=nearest(s.x,x);
   if(s.y[k]==null||Math.abs(s.x[k]-x)>.03*Math.abs(p.xlim[1]-p.xlim[0]))continue;
   row(fmt(s.y[k]),s.points?s.label+', nearest transit':s.label,s.color)}
  if(p.map){const i=nearest(p.map.x,x),j=nearest(p.map.y,y);
   row(fmt(p.map.y[j])+' nm','wavelength');row(fmt(p.map.z[j][i])+'%',p.map.label)}
  hair.style.cssText=`left:${(x0+u*bw)*W}px;top:${y0*H}px;height:${bh*H}px`;
  tip.hidden=hair.hidden=false;
  const left=(x0+u*bw)*W+12;
  tip.style.left=Math.max(0,left+tip.offsetWidth>W?left-24-tip.offsetWidth:left)+'px';
  tip.style.top=(y0+Math.min(w,.6)*bh)*H+'px'};
 f.addEventListener('pointermove',e=>{const r=f.getBoundingClientRect(),
  X=(e.clientX-r.left)/r.width,Y=(e.clientY-r.top)/r.height;
  const k=panels.findIndex(({box:b})=>X>=b[0]&&X<=b[0]+b[2]&&Y>=b[1]&&Y<=b[1]+b[3]);
  if(k<0)return hide();const b=panels[k].box;cur=k;at=(X-b[0])/b[2];
  show(panels[k],at,(Y-b[1])/b[3])});
 f.addEventListener('pointerleave',hide);f.addEventListener('blur',hide);
 f.addEventListener('keydown',e=>{const n=panels.length,
  step={ArrowLeft:[-.01,0],ArrowRight:[.01,0],ArrowUp:[0,n-1],ArrowDown:[0,1]}[e.key];
  if(e.key==='Escape')return hide();if(!step)return;e.preventDefault();
  at=Math.min(1,Math.max(0,at+step[0]));cur=(cur+step[1])%n;show(panels[cur],at,.5)});
});
"""

_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
<header><h1>{title}</h1></header>
<main>
{verdict}
{facts}
{body}
</main>
<footer><p>Data: ESA/Gaia/DPAC. Point at a figure, or focus it and use the arrow keys, to read
values. Made with VariXP {version}.</p></footer>
<script>{script}</script>
</body>
</html>
"""

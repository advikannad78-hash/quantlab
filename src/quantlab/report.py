"""Self-contained zero-CDN interactive HTML lab report generator for quantlab."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .formatting import format_markdown, format_results_csv, format_summaries_csv
from .types import BenchmarkRun


def _safe_json_for_script(obj: object) -> str:
    """Serialize JSON safely for inline ``<script>`` tags (neutralize ``</script>`` sequences)."""
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def render_html_report(run: BenchmarkRun) -> str:
    """Render a self-contained interactive HTML benchmark report with zero external CDN dependencies."""
    payload = {
        "run": run.to_dict(),
        "markdown": format_markdown(run),
        "summaries_csv": format_summaries_csv(run),
        "results_csv": format_results_csv(run),
    }
    data_json = _safe_json_for_script(payload)
    title = html.escape(f"quantlab — {run.suite_name} v{run.suite_version}")
    badge_html = ""
    if run.is_mock or run.disclaimer:
        banner_text = html.escape(
            run.disclaimer
            or "Generated using offline mock calibration backend — illustrative data only."
        )
        badge_html = f'<div class="notice-banner" role="status"><strong>DEMO / CALIBRATION DATA:</strong> {banner_text}</div>'

    return _HTML_TEMPLATE.format(
        title=title,
        suite_name=html.escape(run.suite_name),
        suite_version=html.escape(run.suite_version),
        run_id=html.escape(run.run_id),
        created_at=html.escape(run.created_at),
        badge_html=badge_html,
        data_json=data_json,
    )


def write_html_report(run: BenchmarkRun, output_path: str | Path) -> Path:
    """Write the rendered interactive HTML report to disk."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html_report(run), encoding="utf-8")
    return out


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    --bg: #0b0e14;
    --surface: #121722;
    --surface-2: #181f2d;
    --border: #263042;
    --text: #e6edf7;
    --muted: #93a2b8;
    --accent: #38bdf8;
    --accent-2: #22c55e;
    --warn: #f59e0b;
    --danger: #ef4444;
    --purple: #a78bfa;
    --pink: #f472b6;
    --teal: #2dd4bf;
    --banner-bg: rgba(245, 158, 11, 0.12);
    --banner-border: rgba(245, 158, 11, 0.45);
    --shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
    --font-sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  }}
  [data-theme="light"] {{
    --bg: #f4f6fa;
    --surface: #ffffff;
    --surface-2: #f0f3f8;
    --border: #d5dce6;
    --text: #111827;
    --muted: #526073;
    --accent: #0284c7;
    --accent-2: #16a34a;
    --warn: #d97706;
    --danger: #dc2626;
    --purple: #7c3aed;
    --pink: #db2777;
    --teal: #0d9488;
    --banner-bg: rgba(245, 158, 11, 0.14);
    --banner-border: rgba(217, 119, 6, 0.55);
    --shadow: 0 8px 24px rgba(15, 23, 42, 0.08);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: var(--font-sans);
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1380px;
    margin: 0 auto;
    padding: 20px 24px 48px;
  }}
  header {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
  }}
  .brand h1 {{
    margin: 0;
    font-size: 1.45rem;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  .brand .pill {{
    font-size: 0.72rem;
    font-family: var(--font-mono);
    background: rgba(56, 189, 248, 0.14);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
    padding: 2px 8px;
    border-radius: 999px;
    font-weight: 600;
  }}
  .meta {{
    font-size: 0.82rem;
    color: var(--muted);
    font-family: var(--font-mono);
    margin-top: 4px;
  }}
  .actions {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  button, select, input[type="search"] {{
    background: var(--surface);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 0.82rem;
    font-family: var(--font-sans);
    transition: border-color 0.15s ease, background 0.15s ease;
  }}
  button {{
    cursor: pointer;
    font-weight: 600;
  }}
  button:hover {{
    border-color: var(--accent);
    background: var(--surface-2);
  }}
  button.primary {{
    background: rgba(56, 189, 248, 0.14);
    border-color: rgba(56, 189, 248, 0.45);
    color: var(--accent);
  }}
  .notice-banner {{
    margin-top: 14px;
    padding: 10px 14px;
    background: var(--banner-bg);
    border: 1px solid var(--banner-border);
    border-radius: 10px;
    font-size: 0.85rem;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin: 18px 0;
  }}
  .kpi {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
  }}
  .kpi .label {{
    font-size: 0.75rem;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
  }}
  .kpi .value {{
    font-size: 1.55rem;
    font-weight: 700;
    font-family: var(--font-mono);
    margin: 4px 0 2px;
  }}
  .kpi .sub {{
    font-size: 0.78rem;
    color: var(--muted);
    font-family: var(--font-mono);
  }}
  .grid-2 {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 16px;
    margin-bottom: 16px;
  }}
  @media (max-width: 640px) {{
    .grid-2 {{ grid-template-columns: 1fr; }}
    .wrap {{ padding: 14px; }}
  }}
  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    box-shadow: var(--shadow);
    margin-bottom: 16px;
  }}
  .grid-2 .card {{ margin-bottom: 0; }}
  .card-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: baseline;
    gap: 8px;
    margin-bottom: 10px;
  }}
  .card h2 {{
    margin: 0;
    font-size: 1rem;
    letter-spacing: -0.01em;
  }}
  .card .hint {{
    font-size: 0.78rem;
    color: var(--muted);
  }}
  .svg-host {{
    width: 100%;
    overflow-x: auto;
  }}
  .svg-host svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 8px;
  }}
  .legend-item {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
  .swatch {{
    width: 10px;
    height: 10px;
    border-radius: 3px;
    display: inline-block;
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 10px;
    align-items: center;
  }}
  .table-wrap {{
    overflow-x: auto;
    border: 1px solid var(--border);
    border-radius: 10px;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
  }}
  th, td {{
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    text-align: left;
    white-space: nowrap;
  }}
  th {{
    background: var(--surface-2);
    color: var(--muted);
    font-weight: 700;
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    cursor: pointer;
    user-select: none;
    position: sticky;
    top: 0;
  }}
  th:hover {{ color: var(--text); }}
  td.num, th.num {{ text-align: right; font-family: var(--font-mono); }}
  td.mono {{ font-family: var(--font-mono); }}
  td.wrap-cell {{ white-space: normal; max-width: 340px; color: var(--muted); font-size: 0.78rem; }}
  tbody tr:hover {{ background: rgba(56, 189, 248, 0.06); }}
  .tag {{
    display: inline-block;
    padding: 2px 7px;
    border-radius: 999px;
    font-size: 0.71rem;
    font-family: var(--font-mono);
    font-weight: 600;
  }}
  .tag-ok {{ background: rgba(34, 197, 94, 0.16); color: var(--accent-2); border: 1px solid rgba(34, 197, 94, 0.4); }}
  .tag-fail {{ background: rgba(239, 68, 68, 0.15); color: var(--danger); border: 1px solid rgba(239, 68, 68, 0.4); }}
  .tag-pareto {{ background: rgba(56, 189, 248, 0.16); color: var(--accent); border: 1px solid rgba(56, 189, 248, 0.45); }}
  .tag-quant {{ background: var(--surface-2); color: var(--text); border: 1px solid var(--border); }}
  #tooltip {{
    position: fixed;
    pointer-events: none;
    z-index: 9999;
    background: var(--surface);
    border: 1px solid var(--accent);
    border-radius: 9px;
    padding: 9px 12px;
    font-size: 0.78rem;
    box-shadow: var(--shadow);
    display: none;
    max-width: 280px;
    line-height: 1.45;
  }}
  #toast {{
    position: fixed;
    bottom: 20px;
    right: 20px;
    background: var(--surface-2);
    color: var(--text);
    border: 1px solid var(--accent-2);
    border-radius: 8px;
    padding: 8px 14px;
    font-size: 0.82rem;
    display: none;
    z-index: 10000;
    box-shadow: var(--shadow);
  }}
  .footer {{
    text-align: center;
    font-size: 0.76rem;
    color: var(--muted);
    margin-top: 24px;
    font-family: var(--font-mono);
  }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <h1>quantlab <span class="pill">LOCAL LLM LAB</span></h1>
      <div class="meta">suite: {suite_name} v{suite_version} &bull; run: {run_id} &bull; {created_at}</div>
    </div>
    <div class="actions">
      <button id="btnCopyMd" class="primary" type="button">Copy Markdown</button>
      <button id="btnDlMd" type="button">Export .md</button>
      <button id="btnDlSumCsv" type="button">Export Summary CSV</button>
      <button id="btnDlRawCsv" type="button">Export Raw CSV</button>
      <button id="btnTheme" type="button">Light Mode</button>
    </div>
  </header>

  {badge_html}

  <section class="kpi-grid" id="kpiGrid"></section>

  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2>Pareto Frontier — Speed vs. Quality</h2>
        <span class="hint">Bubble size = estimated VRAM (GB) &bull; dashed line = non-dominated frontier</span>
      </div>
      <div class="svg-host" id="paretoChart"></div>
      <div class="legend" id="paretoLegend"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>VRAM Footprint Breakdown</h2>
        <span class="hint">Weights + KV cache + runtime overhead (GiB)</span>
      </div>
      <div class="svg-host" id="vramChart"></div>
      <div class="legend">
        <span class="legend-item"><span class="swatch" style="background:#38bdf8"></span>Weights</span>
        <span class="legend-item"><span class="swatch" style="background:#a78bfa"></span>KV Cache</span>
        <span class="legend-item"><span class="swatch" style="background:#64748b"></span>Runtime Overhead</span>
      </div>
    </section>
  </div>

  <div class="grid-2" style="margin-top:16px;">
    <section class="card">
      <div class="card-head">
        <h2>Accuracy by Category</h2>
        <span class="hint">Mean task score (%) per model/quantization</span>
      </div>
      <div class="svg-host" id="catChart"></div>
      <div class="legend" id="catLegend"></div>
    </section>

    <section class="card">
      <div class="card-head">
        <h2>TTFT &amp; End-to-End Latency Whiskers</h2>
        <span class="hint">Thin line = min–max &bull; thick bar = p50–p95 &bull; dot = p50 median</span>
      </div>
      <div class="svg-host" id="whiskerChart"></div>
    </section>
  </div>

  <section class="card" style="margin-top:16px;">
    <div class="card-head">
      <h2>Model &amp; Quantization Summary</h2>
      <span class="hint">Click any column header to sort</span>
    </div>
    <div class="table-wrap">
      <table id="summaryTable">
        <thead></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <div class="card-head">
      <h2>Raw Task Results</h2>
      <span class="hint" id="rawCount"></span>
    </div>
    <div class="controls">
      <input type="search" id="rawSearch" placeholder="Search task ID, detail, error...">
      <select id="filterModel"><option value="">All models</option></select>
      <select id="filterCat"><option value="">All categories</option></select>
      <select id="filterStatus">
        <option value="">All statuses</option>
        <option value="pass">Passed</option>
        <option value="fail">Failed</option>
        <option value="error">Errors</option>
      </select>
    </div>
    <div class="table-wrap" style="max-height:480px; overflow-y:auto;">
      <table id="rawTable">
        <thead></thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <div class="footer">Generated offline by quantlab &bull; zero external CDN dependencies &bull; inline SVG &amp; vanilla JS</div>
</div>

<div id="tooltip"></div>
<div id="toast"></div>

<script id="quantlab-data" type="application/json">{data_json}</script>
<script>
(function () {{
  "use strict";
  const PAYLOAD = JSON.parse(document.getElementById("quantlab-data").textContent);
  const RUN = PAYLOAD.run;
  const SUMMARIES = RUN.summaries || [];
  const RESULTS = RUN.results || [];
  const CATEGORIES = RUN.categories || [];
  const PALETTE = ["#38bdf8", "#22c55e", "#f59e0b", "#a78bfa", "#f472b6", "#2dd4bf", "#fb7185", "#60a5fa"];
  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {{
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }}
    if (parent) parent.appendChild(node);
    return node;
  }}

  function cssVar(name) {{
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }}

  function showToast(msg) {{
    const t = document.getElementById("toast");
    t.textContent = msg;
    t.style.display = "block";
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {{ t.style.display = "none"; }}, 2200);
  }}

  const tooltip = document.getElementById("tooltip");
  function showTip(evt, htmlContent) {{
    tooltip.innerHTML = htmlContent;
    tooltip.style.display = "block";
    const pad = 14;
    const x = Math.min(window.innerWidth - tooltip.offsetWidth - pad, evt.clientX + pad);
    const y = Math.min(window.innerHeight - tooltip.offsetHeight - pad, evt.clientY + pad);
    tooltip.style.left = Math.max(8, x) + "px";
    tooltip.style.top = Math.max(8, y) + "px";
  }}
  function hideTip() {{ tooltip.style.display = "none"; }}

  function downloadFile(name, content, mime) {{
    const blob = new Blob([content], {{ type: mime }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("Downloaded " + name);
  }}

  function esc(str) {{
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }}

  function shortLabel(s) {{
    return s.quant + (SUMMARIES.filter(x => x.quant === s.quant).length > 1 ? " · " + s.label : "");
  }}

  // ---- KPI Cards ----
  function renderKPIs() {{
    const grid = document.getElementById("kpiGrid");
    grid.innerHTML = "";
    if (!SUMMARIES.length) return;
    const bestAcc = [...SUMMARIES].sort((a, b) => b.accuracy - a.accuracy || b.tps_mean - a.tps_mean)[0];
    const fastest = [...SUMMARIES].sort((a, b) => b.tps_mean - a.tps_mean)[0];
    const bestEff = [...SUMMARIES].sort((a, b) => b.quality_per_gb - a.quality_per_gb)[0];
    const lowestVram = [...SUMMARIES].sort((a, b) => a.total_vram_gb - b.total_vram_gb)[0];
    const paretoCount = SUMMARIES.filter(s => s.pareto_optimal).length;

    const cards = [
      ["Top Accuracy", (bestAcc.accuracy * 100).toFixed(1) + "%", bestAcc.label + " · " + bestAcc.total_vram_gb.toFixed(2) + " GB"],
      ["Peak Throughput", fastest.tps_mean.toFixed(1) + " tok/s", fastest.label + " · TTFT p50 " + fastest.ttft_p50_ms.toFixed(0) + " ms"],
      ["Best Quality / GB", bestEff.quality_per_gb.toFixed(2), bestEff.label + " (" + (bestEff.accuracy * 100).toFixed(1) + "% / " + bestEff.total_vram_gb.toFixed(2) + " GB)"],
      ["Smallest Footprint", lowestVram.total_vram_gb.toFixed(2) + " GB", lowestVram.label + " · " + paretoCount + "/" + SUMMARIES.length + " Pareto-optimal"],
    ];
    for (const [label, value, sub] of cards) {{
      const d = document.createElement("div");
      d.className = "kpi";
      d.innerHTML = `<div class="label">${{esc(label)}}</div><div class="value">${{esc(value)}}</div><div class="sub">${{esc(sub)}}</div>`;
      grid.appendChild(d);
    }}
  }}

  // ---- Pareto Scatter SVG ----
  function renderPareto() {{
    const host = document.getElementById("paretoChart");
    const leg = document.getElementById("paretoLegend");
    host.innerHTML = ""; leg.innerHTML = "";
    if (!SUMMARIES.length) return;

    const W = 600, H = 340;
    const m = {{ top: 24, right: 28, bottom: 48, left: 54 }};
    const pw = W - m.left - m.right, ph = H - m.top - m.bottom;
    const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, role: "img", "aria-label": "Pareto frontier scatter plot" }}, host);

    const tpsVals = SUMMARIES.map(s => s.tps_mean);
    const accVals = SUMMARIES.map(s => s.accuracy * 100);
    const vramVals = SUMMARIES.map(s => s.total_vram_gb);
    const minX = Math.max(0, Math.floor(Math.min(...tpsVals) * 0.85));
    const maxX = Math.ceil(Math.max(...tpsVals) * 1.12) || 100;
    const minY = Math.max(0, Math.floor((Math.min(...accVals) - 8) / 5) * 5);
    const maxY = Math.min(100, Math.ceil((Math.max(...accVals) + 6) / 5) * 5);
    const minV = Math.min(...vramVals), maxV = Math.max(...vramVals);

    const sx = v => m.left + ((v - minX) / Math.max(1e-6, maxX - minX)) * pw;
    const sy = v => m.top + ph - ((v - minY) / Math.max(1e-6, maxY - minY)) * ph;
    const sr = v => maxV === minV ? 11 : 7 + ((v - minV) / (maxV - minV)) * 13;

    const gridC = cssVar("--border"), textC = cssVar("--muted"), fgC = cssVar("--text"), accC = cssVar("--accent");

    for (let i = 0; i <= 5; i++) {{
      const gy = minY + (i / 5) * (maxY - minY);
      const y = sy(gy);
      el("line", {{ x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: gridC, "stroke-dasharray": "3,4" }}, svg);
      const t = el("text", {{ x: m.left - 8, y: y + 4, "text-anchor": "end", fill: textC, "font-size": 11, "font-family": "var(--font-mono)" }}, svg);
      t.textContent = gy.toFixed(0) + "%";
    }}
    for (let i = 0; i <= 5; i++) {{
      const gx = minX + (i / 5) * (maxX - minX);
      const x = sx(gx);
      el("line", {{ x1: x, y1: m.top, x2: x, y2: H - m.bottom, stroke: gridC, "stroke-dasharray": "3,4" }}, svg);
      const t = el("text", {{ x: x, y: H - m.bottom + 18, "text-anchor": "middle", fill: textC, "font-size": 11, "font-family": "var(--font-mono)" }}, svg);
      t.textContent = gx.toFixed(0);
    }}

    const xLbl = el("text", {{ x: m.left + pw / 2, y: H - 8, "text-anchor": "middle", fill: fgC, "font-size": 12, "font-weight": 600 }}, svg);
    xLbl.textContent = "Throughput (tokens / sec) → faster";
    const yLbl = el("text", {{ x: 16, y: m.top + ph / 2, "text-anchor": "middle", fill: fgC, "font-size": 12, "font-weight": 600, transform: `rotate(-90 16 ${{m.top + ph / 2}})` }}, svg);
    yLbl.textContent = "Accuracy (%) → better";

    const frontier = SUMMARIES.filter(s => s.pareto_optimal).sort((a, b) => a.tps_mean - b.tps_mean);
    if (frontier.length >= 2) {{
      const pts = frontier.map(s => `${{sx(s.tps_mean).toFixed(1)}},${{sy(s.accuracy * 100).toFixed(1)}}`).join(" ");
      el("polyline", {{ points: pts, fill: "none", stroke: accC, "stroke-width": 2, "stroke-dasharray": "6,4", opacity: 0.85 }}, svg);
    }}

    SUMMARIES.forEach((s, idx) => {{
      const cx = sx(s.tps_mean), cy = sy(s.accuracy * 100), r = sr(s.total_vram_gb);
      const color = PALETTE[idx % PALETTE.length];
      if (s.pareto_optimal) {{
        el("circle", {{ cx, cy, r: r + 4, fill: "none", stroke: accC, "stroke-width": 1.6, opacity: 0.75 }}, svg);
      }}
      const c = el("circle", {{ cx, cy, r, fill: color, "fill-opacity": 0.82, stroke: fgC, "stroke-width": s.pareto_optimal ? 1.5 : 0.7, style: "cursor:pointer" }}, svg);
      const lbl = el("text", {{ x: cx, y: cy - r - 6, "text-anchor": "middle", fill: fgC, "font-size": 10.5, "font-family": "var(--font-mono)", "font-weight": s.pareto_optimal ? 700 : 500 }}, svg);
      lbl.textContent = s.quant;

      const tipHtml = `<strong>${{esc(s.label)}}</strong> ${{s.pareto_optimal ? "★ Pareto" : ""}}<br>` +
        `Accuracy: <b>${{(s.accuracy * 100).toFixed(1)}}%</b><br>` +
        `Speed: <b>${{s.tps_mean.toFixed(1)}} tok/s</b> (p50 ${{s.tps_p50.toFixed(1)}})<br>` +
        `TTFT p50: <b>${{s.ttft_p50_ms.toFixed(0)}} ms</b><br>` +
        `VRAM: <b>${{s.total_vram_gb.toFixed(2)}} GB</b> (${{s.quality_per_gb.toFixed(2)}} qual/GB)` +
        (s.perplexity != null ? `<br>PPL: <b>${{s.perplexity.toFixed(2)}}</b>` : "");
      c.addEventListener("mousemove", e => showTip(e, tipHtml));
      c.addEventListener("mouseleave", hideTip);

      const li = document.createElement("span");
      li.className = "legend-item";
      li.innerHTML = `<span class="swatch" style="background:${{color}}"></span>${{esc(s.quant)}}${{s.pareto_optimal ? " ★" : ""}}`;
      leg.appendChild(li);
    }});
  }}

  // ---- VRAM Stacked Horizontal Bar SVG ----
  function renderVRAM() {{
    const host = document.getElementById("vramChart");
    host.innerHTML = "";
    if (!SUMMARIES.length) return;
    const ordered = [...SUMMARIES].sort((a, b) => b.total_vram_gb - a.total_vram_gb);
    const rowH = 34, topPad = 12, botPad = 32, leftPad = 135, rightPad = 68;
    const W = 600, H = topPad + botPad + ordered.length * rowH;
    const pw = W - leftPad - rightPad;
    const maxV = Math.max(...ordered.map(s => s.total_vram_gb), 1) * 1.08;
    const sx = v => (v / maxV) * pw;
    const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, role: "img", "aria-label": "VRAM breakdown chart" }}, host);
    const textC = cssVar("--muted"), fgC = cssVar("--text"), gridC = cssVar("--border");

    for (let i = 0; i <= 4; i++) {{
      const gv = (i / 4) * maxV;
      const x = leftPad + sx(gv);
      el("line", {{ x1: x, y1: topPad, x2: x, y2: H - botPad, stroke: gridC, "stroke-dasharray": "3,4" }}, svg);
      const t = el("text", {{ x, y: H - botPad + 16, "text-anchor": "middle", fill: textC, "font-size": 10.5, "font-family": "var(--font-mono)" }}, svg);
      t.textContent = gv.toFixed(1) + "G";
    }}

    ordered.forEach((s, i) => {{
      const y = topPad + i * rowH + 6;
      const bh = 20;
      const name = el("text", {{ x: leftPad - 10, y: y + 14, "text-anchor": "end", fill: fgC, "font-size": 11, "font-family": "var(--font-mono)" }}, svg);
      name.textContent = shortLabel(s).slice(0, 18);

      const g = el("g", {{ style: "cursor:pointer" }}, svg);
      let curX = leftPad;
      const segs = [
        ["Weights", s.weights_gb, "#38bdf8"],
        ["KV Cache", s.kv_cache_gb, "#a78bfa"],
        ["Overhead", s.overhead_gb, "#64748b"],
      ];
      segs.forEach(([label, val, col]) => {{
        const w = Math.max(0, sx(val));
        el("rect", {{ x: curX, y, width: w, height: bh, fill: col, rx: label === "Weights" ? 3 : 0 }}, g);
        curX += w;
      }});
      const tot = el("text", {{ x: curX + 6, y: y + 14, fill: fgC, "font-size": 11, "font-family": "var(--font-mono)", "font-weight": 600 }}, svg);
      tot.textContent = s.total_vram_gb.toFixed(2) + " GB";
      g.addEventListener("mousemove", e => showTip(e,
        `<strong>${{esc(s.label)}}</strong> (${{s.bits_per_weight.toFixed(2)}} bpw)<br>` +
        `Weights: <b>${{s.weights_gb.toFixed(2)}} GB</b><br>` +
        `KV Cache (${{s.context_length}} ctx): <b>${{s.kv_cache_gb.toFixed(2)}} GB</b><br>` +
        `Overhead: <b>${{s.overhead_gb.toFixed(2)}} GB</b><br>` +
        `Total: <b>${{s.total_vram_gb.toFixed(2)}} GB</b>`
      ));
      g.addEventListener("mouseleave", hideTip);
    }});
  }}

  // ---- Grouped Category Accuracy Bars ----
  function renderCategoryBars() {{
    const host = document.getElementById("catChart");
    const leg = document.getElementById("catLegend");
    host.innerHTML = ""; leg.innerHTML = "";
    if (!SUMMARIES.length || !CATEGORIES.length) return;

    const W = 600, H = 310;
    const m = {{ top: 20, right: 16, bottom: 52, left: 46 }};
    const pw = W - m.left - m.right, ph = H - m.top - m.bottom;
    const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, role: "img", "aria-label": "Accuracy by category bars" }}, host);
    const gridC = cssVar("--border"), textC = cssVar("--muted"), fgC = cssVar("--text");

    for (let i = 0; i <= 4; i++) {{
      const pct = i * 25;
      const y = m.top + ph - (pct / 100) * ph;
      el("line", {{ x1: m.left, y1: y, x2: W - m.right, y2: y, stroke: gridC, "stroke-dasharray": "3,4" }}, svg);
      const t = el("text", {{ x: m.left - 8, y: y + 4, "text-anchor": "end", fill: textC, "font-size": 10.5, "font-family": "var(--font-mono)" }}, svg);
      t.textContent = pct + "%";
    }}

    const groupW = pw / CATEGORIES.length;
    const innerW = groupW * 0.8;
    const barW = Math.max(4, innerW / SUMMARIES.length - 1);

    CATEGORIES.forEach((cat, ci) => {{
      const gx = m.left + ci * groupW + (groupW - innerW) / 2;
      const lbl = el("text", {{ x: m.left + ci * groupW + groupW / 2, y: H - m.bottom + 18, "text-anchor": "middle", fill: fgC, "font-size": 11 }}, svg);
      lbl.textContent = cat.replace(/_/g, " ");

      SUMMARIES.forEach((s, si) => {{
        const score = (s.category_scores && s.category_scores[cat] != null) ? s.category_scores[cat] * 100 : 0;
        const bh = (score / 100) * ph;
        const x = gx + si * (barW + 1);
        const y = m.top + ph - bh;
        const col = PALETTE[si % PALETTE.length];
        const rect = el("rect", {{ x, y, width: barW, height: Math.max(1, bh), fill: col, rx: 2, style: "cursor:pointer" }}, svg);
        rect.addEventListener("mousemove", e => showTip(e, `<strong>${{esc(s.label)}}</strong><br>${{esc(cat)}}: <b>${{score.toFixed(1)}}%</b>`));
        rect.addEventListener("mouseleave", hideTip);
      }});
    }});

    SUMMARIES.forEach((s, si) => {{
      const li = document.createElement("span");
      li.className = "legend-item";
      li.innerHTML = `<span class="swatch" style="background:${{PALETTE[si % PALETTE.length]}}"></span>${{esc(s.quant)}}`;
      leg.appendChild(li);
    }});
  }}

  // ---- TTFT & Latency Whiskers ----
  function renderWhiskers() {{
    const host = document.getElementById("whiskerChart");
    host.innerHTML = "";
    if (!SUMMARIES.length) return;
    const rowH = 34, topPad = 26, botPad = 28, leftPad = 92, gap = 28, rightPad = 20;
    const W = 600, H = topPad + botPad + SUMMARIES.length * rowH;
    const panelW = (W - leftPad - gap - rightPad) / 2;
    const svg = el("svg", {{ viewBox: `0 0 ${{W}} ${{H}}`, role: "img", "aria-label": "TTFT and latency whiskers" }}, host);
    const gridC = cssVar("--border"), textC = cssVar("--muted"), fgC = cssVar("--text");

    const panels = [
      {{ title: "TTFT (ms)", x0: leftPad, minK: "ttft_min_ms", p50K: "ttft_p50_ms", p95K: "ttft_p95_ms", maxK: "ttft_max_ms", color: "#38bdf8" }},
      {{ title: "End-to-End Latency (ms)", x0: leftPad + panelW + gap, minK: "latency_min_ms", p50K: "latency_p50_ms", p95K: "latency_p95_ms", maxK: "latency_max_ms", color: "#22c55e" }},
    ];

    SUMMARIES.forEach((s, i) => {{
      const cy = topPad + i * rowH + rowH / 2;
      const lbl = el("text", {{ x: leftPad - 8, y: cy + 4, "text-anchor": "end", fill: fgC, "font-size": 11, "font-family": "var(--font-mono)" }}, svg);
      lbl.textContent = s.quant;
    }});

    panels.forEach(p => {{
      const title = el("text", {{ x: p.x0 + panelW / 2, y: 15, "text-anchor": "middle", fill: fgC, "font-size": 11.5, "font-weight": 600 }}, svg);
      title.textContent = p.title;
      const maxVal = Math.max(...SUMMARIES.map(s => Math.max(s[p.maxK] || 0, s[p.p95K] || 0)), 1) * 1.1;
      const sx = v => p.x0 + (v / maxVal) * panelW;

      for (let t = 0; t <= 3; t++) {{
        const gv = (t / 3) * maxVal;
        const x = sx(gv);
        el("line", {{ x1: x, y1: topPad, x2: x, y2: H - botPad, stroke: gridC, "stroke-dasharray": "3,4" }}, svg);
        const tx = el("text", {{ x, y: H - 10, "text-anchor": "middle", fill: textC, "font-size": 10, "font-family": "var(--font-mono)" }}, svg);
        tx.textContent = gv >= 1000 ? (gv / 1000).toFixed(1) + "s" : gv.toFixed(0);
      }}

      SUMMARIES.forEach((s, i) => {{
        const cy = topPad + i * rowH + rowH / 2;
        const mn = s[p.minK] || 0, p50 = s[p.p50K] || 0, p95 = s[p.p95K] || 0, mx = Math.max(s[p.maxK] || 0, p95);
        const g = el("g", {{ style: "cursor:pointer" }}, svg);
        el("line", {{ x1: sx(mn), y1: cy, x2: sx(mx), y2: cy, stroke: textC, "stroke-width": 1.6 }}, g);
        el("line", {{ x1: sx(mn), y1: cy - 5, x2: sx(mn), y2: cy + 5, stroke: textC, "stroke-width": 1.4 }}, g);
        el("line", {{ x1: sx(mx), y1: cy - 5, x2: sx(mx), y2: cy + 5, stroke: textC, "stroke-width": 1.4 }}, g);
        el("line", {{ x1: sx(p50), y1: cy, x2: sx(p95), y2: cy, stroke: p.color, "stroke-width": 6, "stroke-linecap": "round", opacity: 0.78 }}, g);
        el("circle", {{ cx: sx(p50), cy, r: 4.5, fill: fgC, stroke: p.color, "stroke-width": 2 }}, g);
        g.addEventListener("mousemove", e => showTip(e,
          `<strong>${{esc(s.label)}}</strong> — ${{p.title}}<br>` +
          `min: <b>${{mn.toFixed(0)}} ms</b> &bull; p50: <b>${{p50.toFixed(0)}} ms</b><br>` +
          `p95: <b>${{p95.toFixed(0)}} ms</b> &bull; max: <b>${{mx.toFixed(0)}} ms</b>`
        ));
        g.addEventListener("mouseleave", hideTip);
      }});
    }});
  }}

  // ---- Summary Table ----
  const sumCols = [
    ["label", "Model", false, s => s.label],
    ["quant", "Quant", false, s => s.quant],
    ["total_vram_gb", "VRAM (GB)", true, s => s.total_vram_gb.toFixed(2)],
    ["accuracy", "Accuracy", true, s => (s.accuracy * 100).toFixed(1) + "%"],
    ["ttft_p50_ms", "TTFT p50", true, s => s.ttft_p50_ms.toFixed(0) + " ms"],
    ["ttft_p95_ms", "TTFT p95", true, s => s.ttft_p95_ms.toFixed(0) + " ms"],
    ["tps_mean", "tok/s", true, s => s.tps_mean.toFixed(1)],
    ["tps_p95", "tok/s p95", true, s => s.tps_p95.toFixed(1)],
    ["latency_p50_ms", "Lat p50", true, s => s.latency_p50_ms.toFixed(0) + " ms"],
    ["perplexity", "PPL", true, s => s.perplexity != null ? s.perplexity.toFixed(2) : "—"],
    ["entropy", "Entropy", true, s => s.entropy != null ? s.entropy.toFixed(2) : "—"],
    ["quality_per_gb", "Qual/GB", true, s => s.quality_per_gb.toFixed(2)],
    ["pareto_optimal", "Pareto", false, s => s.pareto_optimal ? '<span class="tag tag-pareto">★ Optimal</span>' : "—"],
  ];
  let sumSort = {{ key: "accuracy", dir: -1 }};

  function renderSummaryTable() {{
    const thead = document.querySelector("#summaryTable thead");
    const tbody = document.querySelector("#summaryTable tbody");
    thead.innerHTML = "<tr>" + sumCols.map(([k, lbl, isNum]) => {{
      const arrow = sumSort.key === k ? (sumSort.dir > 0 ? " ▲" : " ▼") : "";
      return `<th class="${{isNum ? "num" : ""}}" data-k="${{k}}">${{lbl}}${{arrow}}</th>`;
    }}).join("") + "</tr>";
    thead.querySelectorAll("th").forEach(th => th.addEventListener("click", () => {{
      const k = th.dataset.k;
      sumSort = {{ key: k, dir: sumSort.key === k ? -sumSort.dir : -1 }};
      renderSummaryTable();
    }}));

    const sorted = [...SUMMARIES].sort((a, b) => {{
      const av = a[sumSort.key] ?? -Infinity, bv = b[sumSort.key] ?? -Infinity;
      if (typeof av === "string" || typeof bv === "string") return String(av).localeCompare(String(bv)) * sumSort.dir;
      return (Number(av) - Number(bv)) * sumSort.dir;
    }});
    tbody.innerHTML = sorted.map(s => "<tr>" + sumCols.map(([k, , isNum, fmt]) => {{
      const val = fmt(s);
      const cell = k === "quant" ? `<span class="tag tag-quant">${{esc(val)}}</span>` : (k === "pareto_optimal" ? val : esc(val));
      return `<td class="${{isNum ? "num" : (k === "label" ? "mono" : "")}}">${{cell}}</td>`;
    }}).join("") + "</tr>").join("");
  }}

  // ---- Raw Results Table ----
  const rawCols = [
    ["model_label", "Model", false],
    ["task_id", "Task ID", false],
    ["category", "Category", false],
    ["passed", "Status", false],
    ["score", "Score", true],
    ["ttft_ms", "TTFT ms", true],
    ["tokens_per_sec", "tok/s", true],
    ["latency_ms", "Lat ms", true],
    ["perplexity", "PPL", true],
    ["eval_detail", "Detail", false],
  ];
  let rawSort = {{ key: "task_id", dir: 1 }};

  function populateFilters() {{
    const fm = document.getElementById("filterModel");
    [...new Set(RESULTS.map(r => r.model_label))].forEach(m => {{
      const o = document.createElement("option"); o.value = m; o.textContent = m; fm.appendChild(o);
    }});
    const fc = document.getElementById("filterCat");
    CATEGORIES.forEach(c => {{
      const o = document.createElement("option"); o.value = c; o.textContent = c; fc.appendChild(o);
    }});
  }}

  function renderRawTable() {{
    const q = document.getElementById("rawSearch").value.trim().toLowerCase();
    const fm = document.getElementById("filterModel").value;
    const fc = document.getElementById("filterCat").value;
    const fs = document.getElementById("filterStatus").value;

    const filtered = RESULTS.filter(r => {{
      if (fm && r.model_label !== fm) return false;
      if (fc && r.category !== fc) return false;
      if (fs === "pass" && (!r.passed || r.error)) return false;
      if (fs === "fail" && (r.passed || r.error)) return false;
      if (fs === "error" && !r.error) return false;
      if (q) {{
        const hay = (r.task_id + " " + r.model_label + " " + r.category + " " + (r.eval_detail || "") + " " + (r.error || "")).toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    filtered.sort((a, b) => {{
      const av = a[rawSort.key] ?? "", bv = b[rawSort.key] ?? "";
      if (typeof av === "number" && typeof bv === "number") return (av - bv) * rawSort.dir;
      return String(av).localeCompare(String(bv)) * rawSort.dir;
    }});

    document.getElementById("rawCount").textContent = `${{filtered.length}} / ${{RESULTS.length}} rows`;
    const thead = document.querySelector("#rawTable thead");
    thead.innerHTML = "<tr>" + rawCols.map(([k, lbl, isNum]) => {{
      const arrow = rawSort.key === k ? (rawSort.dir > 0 ? " ▲" : " ▼") : "";
      return `<th class="${{isNum ? "num" : ""}}" data-k="${{k}}">${{lbl}}${{arrow}}</th>`;
    }}).join("") + "</tr>";
    thead.querySelectorAll("th").forEach(th => th.addEventListener("click", () => {{
      const k = th.dataset.k;
      rawSort = {{ key: k, dir: rawSort.key === k ? -rawSort.dir : 1 }};
      renderRawTable();
    }}));

    const tbody = document.querySelector("#rawTable tbody");
    tbody.innerHTML = filtered.map(r => {{
      const statusTag = r.error
        ? `<span class="tag tag-fail">ERR</span>`
        : (r.passed ? `<span class="tag tag-ok">PASS</span>` : `<span class="tag tag-fail">FAIL</span>`);
      return `<tr>
        <td class="mono">${{esc(r.model_label)}}</td>
        <td class="mono">${{esc(r.task_id)}}</td>
        <td>${{esc(r.category)}}</td>
        <td>${{statusTag}}</td>
        <td class="num">${{Number(r.score).toFixed(2)}}</td>
        <td class="num">${{Number(r.ttft_ms).toFixed(0)}}</td>
        <td class="num">${{Number(r.tokens_per_sec).toFixed(1)}}</td>
        <td class="num">${{Number(r.latency_ms).toFixed(0)}}</td>
        <td class="num">${{r.perplexity != null ? Number(r.perplexity).toFixed(2) : "—"}}</td>
        <td class="wrap-cell">${{esc(r.error || r.eval_detail || "")}}</td>
      </tr>`;
    }}).join("");
  }}

  function renderCharts() {{
    renderPareto();
    renderVRAM();
    renderCategoryBars();
    renderWhiskers();
  }}

  // ---- Controls ----
  document.getElementById("btnCopyMd").addEventListener("click", async () => {{
    try {{
      await navigator.clipboard.writeText(PAYLOAD.markdown);
      showToast("Copied Markdown table to clipboard");
    }} catch {{
      const ta = document.createElement("textarea");
      ta.value = PAYLOAD.markdown; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); ta.remove();
      showToast("Copied Markdown table to clipboard");
    }}
  }});
  document.getElementById("btnDlMd").addEventListener("click", () => downloadFile("BENCHMARK.md", PAYLOAD.markdown, "text/markdown;charset=utf-8"));
  document.getElementById("btnDlSumCsv").addEventListener("click", () => downloadFile("quantlab_summaries.csv", PAYLOAD.summaries_csv, "text/csv;charset=utf-8"));
  document.getElementById("btnDlRawCsv").addEventListener("click", () => downloadFile("quantlab_results.csv", PAYLOAD.results_csv, "text/csv;charset=utf-8"));
  document.getElementById("btnTheme").addEventListener("click", function () {{
    const cur = document.documentElement.getAttribute("data-theme");
    const next = cur === "light" ? "dark" : "light";
    document.documentElement.setAttribute("data-theme", next);
    this.textContent = next === "light" ? "Dark Mode" : "Light Mode";
    renderCharts();
  }});

  ["rawSearch", "filterModel", "filterCat", "filterStatus"].forEach(id => {{
    const elNode = document.getElementById(id);
    elNode.addEventListener("input", renderRawTable);
    elNode.addEventListener("change", renderRawTable);
  }});

  populateFilters();
  renderKPIs();
  renderCharts();
  renderSummaryTable();
  renderRawTable();
}})();
</script>
</body>
</html>
"""

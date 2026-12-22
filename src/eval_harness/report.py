from __future__ import annotations

import html
import json
from pathlib import Path

from eval_harness.regression import RegressionDiff
from eval_harness.runner import CaseResult, EvalRunReport, TraceEvidence


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _format_ms(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} ms"


def _render_diff_section(diff: RegressionDiff) -> str:
    status_cls = "pill-pass" if diff.passed else "pill-fail"
    status_txt = "GATE PASSED" if diff.passed else "GATE FAILED"

    rows = []
    for m in diff.metric_deltas:
        flag_cls = "pill-fail" if m.regressed else "pill-pass"
        flag_txt = "REGRESSED" if m.regressed else "OK"
        rows.append(
            "<tr>"
            f"<td><code>{_esc(m.metric)}</code></td>"
            f"<td class=\"num\">{m.baseline:.4f}</td>"
            f"<td class=\"num\">{m.candidate:.4f}</td>"
            f"<td class=\"num\"><code>{m.delta:+.4f}</code></td>"
            f"<td><span class=\"pill {flag_cls}\">{flag_txt}</span></td>"
            "</tr>"
        )

    reasons_html = ""
    if diff.failure_reasons:
        items = "".join(f"<li>{_esc(r)}</li>" for r in diff.failure_reasons)
        reasons_html = (
            f"<div class=\"callout-fail\"><strong>Gate Failures</strong>"
            f"<ul>{items}</ul></div>"
        )

    badges = []
    if diff.regressed_case_ids:
        reg_tags = " ".join(f"<code>{_esc(cid)}</code>" for cid in diff.regressed_case_ids)
        badges.append(f"<p><strong>Regressed cases:</strong> {reg_tags}</p>")
    if diff.fixed_case_ids:
        fix_tags = " ".join(f"<code>{_esc(cid)}</code>" for cid in diff.fixed_case_ids)
        badges.append(f"<p><strong>Fixed cases:</strong> {fix_tags}</p>")

    delta_table = (
        "<table><thead><tr>"
        "<th>Metric</th><th class=\"num\">Baseline</th><th class=\"num\">Candidate</th>"
        "<th class=\"num\">Delta</th><th>Status</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        if rows
        else "<p class=\"muted\">No shared metrics between baseline and candidate.</p>"
    )

    return (
        "<section class=\"panel\">"
        "<div class=\"panel-head\">"
        "<h2>Regression Diff vs Baseline</h2>"
        f"<span class=\"pill {status_cls}\">{status_txt}</span>"
        "</div>"
        f"<p>Pass rate: <strong>{diff.candidate_pass_rate:.1%}</strong> "
        f"(baseline {diff.baseline_pass_rate:.1%}, delta "
        f"<code>{diff.pass_rate_delta:+.1%}</code>)</p>"
        f"{reasons_html}{delta_table}{''.join(badges)}"
        "</section>"
    )


def _render_evidence(ev: TraceEvidence) -> str:
    ref_html = (
        _esc(ev.reference_answer)
        if ev.reference_answer
        else "<span class=\"muted\">—</span>"
    )
    ans_html = _esc(ev.final_answer) if ev.final_answer else "<span class=\"muted\">(empty)</span>"

    chunks_html = ""
    if ev.expected_chunk_ids or ev.retrieved_chunks:
        expected_set = set(ev.expected_chunk_ids)
        retrieved_ids = {c.chunk_id for c in ev.retrieved_chunks}
        chunk_rows = []
        for chunk in ev.retrieved_chunks:
            tag = (
                "<span class=\"pill pill-pass\">HIT</span>"
                if chunk.chunk_id in expected_set
                else "<span class=\"pill pill-muted\">EXTRA</span>"
            )
            score_txt = "—" if chunk.score is None else f"{chunk.score:.3f}"
            chunk_rows.append(
                "<tr>"
                f"<td class=\"num\">{chunk.rank}</td>"
                f"<td><code>{_esc(chunk.chunk_id)}</code></td>"
                f"<td>{tag}</td>"
                f"<td class=\"num\">{score_txt}</td>"
                f"<td class=\"wrap\">{_esc(chunk.text)}</td>"
                "</tr>"
            )
        missing = [cid for cid in ev.expected_chunk_ids if cid not in retrieved_ids]
        missing_html = (
            f"<p class=\"missing\"><strong>Missing expected chunks:</strong> "
            f"{' '.join(f'<code>{_esc(cid)}</code>' for cid in missing)}</p>"
            if missing
            else ""
        )
        chunks_html = (
            "<h4>Retrieved Chunks</h4>"
            f"{missing_html}"
            "<table><thead><tr>"
            "<th class=\"num\">Rank</th><th>Chunk ID</th><th>Match</th>"
            "<th class=\"num\">Score</th><th>Excerpt</th>"
            f"</tr></thead><tbody>{''.join(chunk_rows)}</tbody></table>"
        )

    spans_html = ""
    if ev.spans:
        span_rows = []
        for span in ev.spans:
            args_str = json.dumps(span.arguments, ensure_ascii=False, default=str)
            out_txt = _esc(span.error) if span.error else _esc(span.output or "—")
            out_cls = "wrap err-text" if span.error else "wrap"
            span_rows.append(
                "<tr>"
                f"<td class=\"num\">{span.step_index}</td>"
                f"<td><code>{_esc(span.span_type)}</code></td>"
                f"<td>{_esc(span.agent_name)}</td>"
                f"<td><code>{_esc(span.target_name)}</code></td>"
                f"<td class=\"wrap\"><code>{_esc(args_str)}</code></td>"
                f"<td class=\"{out_cls}\">{out_txt}</td>"
                f"<td class=\"num\">{span.latency_ms:.1f} ms</td>"
                "</tr>"
            )
        exp_meta = []
        if ev.expected_tools:
            exp_meta.append(f"Expected tools: <code>{_esc(ev.expected_tools)}</code>")
        if ev.expected_handoffs:
            exp_meta.append(f"Expected handoffs: <code>{_esc(ev.expected_handoffs)}</code>")
        meta_line = f"<p class=\"muted\">{' · '.join(exp_meta)}</p>" if exp_meta else ""
        spans_html = (
            "<h4>Agent Trajectory Spans</h4>"
            f"{meta_line}"
            "<table><thead><tr>"
            "<th class=\"num\">Step</th><th>Type</th><th>Agent</th><th>Target</th>"
            "<th>Arguments</th><th>Output / Error</th><th class=\"num\">Latency</th>"
            f"</tr></thead><tbody>{''.join(span_rows)}</tbody></table>"
        )

    total_tokens = ev.prompt_tokens + ev.completion_tokens
    return (
        "<div class=\"evidence\">"
        f"<p><strong>Query:</strong> {_esc(ev.query)}</p>"
        "<div class=\"two-col\">"
        f"<div class=\"subbox\"><h4>Final Answer</h4><p class=\"pre\">{ans_html}</p></div>"
        f"<div class=\"subbox\"><h4>Reference Answer</h4><p class=\"pre\">{ref_html}</p></div>"
        "</div>"
        f"{chunks_html}{spans_html}"
        f"<p class=\"muted\">Tokens: {ev.prompt_tokens} prompt + "
        f"{ev.completion_tokens} completion = {total_tokens} total</p>"
        "</div>"
    )


def _render_case_card(res: CaseResult, *, auto_open: bool, is_regressed: bool) -> str:
    status_cls = "pill-pass" if res.passed else "pill-fail"
    status_txt = "PASS" if res.passed else "FAIL"
    open_attr = " open" if auto_open else ""
    reg_badge = " <span class=\"pill pill-warn\">REGRESSED</span>" if is_regressed else ""
    tags_txt = " ".join(f"<span class=\"tag\">{_esc(t)}</span>" for t in res.tags)

    metric_rows = []
    for m in res.metrics:
        m_cls = "pill-pass" if m.passed else "pill-fail"
        m_txt = "PASS" if m.passed else "FAIL"
        reason_txt = _esc(m.reason) if m.reason else "<span class=\"muted\">—</span>"
        metric_rows.append(
            "<tr>"
            f"<td><code>{_esc(m.name)}</code></td>"
            f"<td>{_esc(m.plane)}</td>"
            f"<td class=\"num\">{m.score:.4f}</td>"
            f"<td><span class=\"pill {m_cls}\">{m_txt}</span></td>"
            f"<td class=\"wrap\">{reason_txt}</td>"
            "</tr>"
        )

    metrics_html = (
        "<table><thead><tr>"
        "<th>Metric</th><th>Plane</th><th class=\"num\">Score</th>"
        "<th>Status</th><th>Reason</th>"
        f"</tr></thead><tbody>{''.join(metric_rows)}</tbody></table>"
        if metric_rows
        else "<p class=\"muted\">No metric checks recorded.</p>"
    )

    err_html = (
        f"<div class=\"callout-fail\"><strong>System Error:</strong> "
        f"<code>{_esc(res.error)}</code></div>"
        if res.error
        else ""
    )

    ev_html = (
        _render_evidence(res.evidence)
        if res.evidence is not None
        else "<p class=\"muted\">Trace evidence omitted for passing case. "
        "Re-run with <code>--include-passing-evidence</code> to inspect it.</p>"
    )

    search_blob = _esc(
        " ".join(
            [
                res.case_id,
                res.system_type,
                res.failure_mode,
                " ".join(res.tags),
                res.evidence.query if res.evidence else "",
            ]
        ).lower()
    )

    return (
        f"<details class=\"case-card\" data-status=\"{'pass' if res.passed else 'fail'}\" "
        f"data-mode=\"{_esc(res.failure_mode)}\" data-search=\"{search_blob}\"{open_attr}>"
        "<summary>"
        f"<span class=\"pill {status_cls}\">{status_txt}</span>"
        f"<code>{_esc(res.case_id)}</code>{reg_badge}"
        f"<span class=\"meta\">{_esc(res.system_type)} · {_esc(res.failure_mode)}</span>"
        f"<span class=\"tags\">{tags_txt}</span>"
        f"<span class=\"summary-metrics\">{res.total_latency_ms:.1f} ms · "
        f"${res.estimated_cost_usd:.4f}</span>"
        "</summary>"
        f"<div class=\"case-body\">{err_html}{metrics_html}{ev_html}</div>"
        "</details>"
    )


_CSS = """
:root {
  color-scheme: light;
  --bg: #f6f7f9;
  --card: #ffffff;
  --border: #dfe3ea;
  --text: #1b2230;
  --muted: #606a7c;
  --pass-bg: #e6f6ec;
  --pass-fg: #146c3a;
  --fail-bg: #fdeaea;
  --fail-fg: #a11d24;
  --warn-bg: #fff4df;
  --warn-fg: #8c5400;
  --bar: #2563eb;
  --bar-fail: #dc2626;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.45;
  font-size: 14px;
}
.container { max-width: 1180px; margin: 0 auto; }
header {
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 16px; flex-wrap: wrap; margin-bottom: 20px;
}
header h1 { margin: 0 0 4px 0; font-size: 22px; }
.muted { color: var(--muted); font-size: 13px; }
.kpis {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 12px; margin-bottom: 18px;
}
.kpi, .panel {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 14px 16px;
}
.panel { margin-bottom: 18px; }
.panel-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.panel h2 { margin: 0 0 12px 0; font-size: 16px; }
.kpi-label { font-size: 12px; color: var(--muted); text-transform: uppercase; }
.kpi-val { font-size: 22px; font-weight: 700; margin-top: 4px; }
.two-col { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
.subbox { background: #fafbfc; border: 1px solid var(--border); border-radius: 8px; padding: 10px; }
.subbox h4, .evidence h4 { margin: 10px 0 6px 0; font-size: 13px; }
.subbox h4 { margin-top: 0; }
.pre { white-space: pre-wrap; margin: 0; }
table { width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 13px; }
th, td {
  border-bottom: 1px solid var(--border); padding: 7px 8px;
  text-align: left; vertical-align: top;
}
th { background: #f2f4f8; font-weight: 600; font-size: 12px; }
.num { text-align: right; white-space: nowrap; }
.wrap { word-break: break-word; max-width: 380px; }
code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  background: #f0f2f6; padding: 1px 5px; border-radius: 4px;
}
.pill {
  display: inline-block; padding: 2px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 700; letter-spacing: 0.02em;
}
.pill-pass { background: var(--pass-bg); color: var(--pass-fg); }
.pill-fail { background: var(--fail-bg); color: var(--fail-fg); }
.pill-warn { background: var(--warn-bg); color: var(--warn-fg); }
.pill-muted { background: #eceff4; color: var(--muted); }
.tag {
  display: inline-block; background: #eef2ff; color: #3730a3;
  padding: 1px 6px; border-radius: 4px; font-size: 11px; margin-right: 4px;
}
.bar-track { background: #e8ecf2; height: 8px; border-radius: 99px; overflow: hidden; }
.bar-fill { background: var(--bar); height: 100%; }
.bar-fill-fail { background: var(--bar-fail); height: 100%; }
.callout-fail {
  background: var(--fail-bg); color: var(--fail-fg);
  border-radius: 8px; padding: 10px 12px; margin: 10px 0;
}
.callout-fail ul { margin: 6px 0 0 18px; padding: 0; }
.missing, .err-text { color: var(--fail-fg); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }
.controls button, .controls select, .controls input {
  border: 1px solid var(--border); background: #fff; border-radius: 6px;
  padding: 6px 10px; font-size: 13px; color: var(--text);
}
.controls button.active { background: var(--text); color: #fff; border-color: var(--text); }
.controls input { flex: 1; min-width: 180px; }
.case-card {
  border: 1px solid var(--border); border-radius: 8px; margin-bottom: 10px; background: #fff;
}
.case-card summary {
  cursor: pointer; padding: 10px 12px; display: flex; flex-wrap: wrap;
  align-items: center; gap: 8px; list-style: none;
}
.case-card summary::-webkit-details-marker { display: none; }
.summary-metrics { margin-left: auto; color: var(--muted); font-size: 12px; }
.case-body { padding: 0 12px 12px 12px; border-top: 1px solid var(--border); }
.evidence { margin-top: 12px; }
.hidden { display: none !important; }
"""

_SCRIPT = """
(function() {
  let activeStatus = 'all';
  const buttons = document.querySelectorAll('[data-filter-status]');
  const modeSel = document.getElementById('mode-filter');
  const searchInput = document.getElementById('case-search');
  const cards = document.querySelectorAll('.case-card');
  const countEl = document.getElementById('visible-count');

  function applyFilters() {
    const mode = modeSel.value;
    const term = searchInput.value.trim().toLowerCase();
    let visible = 0;
    cards.forEach(function(card) {
      const okStatus = activeStatus === 'all' || card.dataset.status === activeStatus;
      const okMode = mode === 'all' || card.dataset.mode === mode;
      const okSearch = !term || (card.dataset.search || '').includes(term);
      const show = okStatus && okMode && okSearch;
      card.classList.toggle('hidden', !show);
      if (show) visible += 1;
    });
    countEl.textContent = visible + ' / ' + cards.length + ' cases';
  }

  buttons.forEach(function(btn) {
    btn.addEventListener('click', function() {
      buttons.forEach(function(b) { b.classList.remove('active'); });
      btn.classList.add('active');
      activeStatus = btn.dataset.filterStatus;
      applyFilters();
    });
  });
  modeSel.addEventListener('change', applyFilters);
  searchInput.addEventListener('input', applyFilters);
  applyFilters();
})();
"""


def render_html_report(
    report: EvalRunReport,
    *,
    diff: RegressionDiff | None = None,
    title: str = "RAG & Agent Evaluation Report",
) -> str:
    """Render an EvalRunReport (and optional RegressionDiff) as a self-contained HTML page."""
    overall_ok = diff.passed if diff is not None else (report.passed_cases == report.total_cases)
    badge_cls = "pill-pass" if overall_ok else "pill-fail"
    badge_txt = (
        ("GATE PASSED" if diff.passed else "GATE FAILED")
        if diff is not None
        else ("ALL PASSED" if overall_ok else "FAILURES FOUND")
    )

    metric_rows = []
    for name, s in sorted(report.metric_summaries.items()):
        pct = max(0, min(100, int(round(s.mean_score * 100))))
        metric_rows.append(
            "<tr>"
            f"<td><code>{_esc(name)}</code></td>"
            f"<td class=\"num\">{s.count}</td>"
            f"<td class=\"num\">{s.mean_score:.4f}</td>"
            f"<td class=\"num\">{s.pass_rate:.1%}</td>"
            f"<td style=\"width:130px\"><div class=\"bar-track\">"
            f"<div class=\"bar-fill\" style=\"width:{pct}%\"></div></div></td>"
            "</tr>"
        )
    metrics_panel = (
        "<table><thead><tr>"
        "<th>Metric</th><th class=\"num\">N</th><th class=\"num\">Mean</th>"
        "<th class=\"num\">Pass %</th><th></th>"
        f"</tr></thead><tbody>{''.join(metric_rows)}</tbody></table>"
        if metric_rows
        else "<p class=\"muted\">No metrics recorded.</p>"
    )

    attr_rows = []
    total_failed = max(1, report.total_cases - report.passed_cases)
    for mode, count in sorted(report.failure_attribution.items(), key=lambda kv: (-kv[1], kv[0])):
        pct = max(0, min(100, int(round((count / total_failed) * 100))))
        attr_rows.append(
            "<tr>"
            f"<td><code>{_esc(mode)}</code></td>"
            f"<td class=\"num\">{count}</td>"
            f"<td style=\"width:130px\"><div class=\"bar-track\">"
            f"<div class=\"bar-fill-fail\" style=\"width:{pct}%\"></div></div></td>"
            "</tr>"
        )
    attr_panel = (
        "<table><thead><tr><th>Failure Mode</th><th class=\"num\">Count</th><th></th>"
        f"</tr></thead><tbody>{''.join(attr_rows)}</tbody></table>"
        if attr_rows
        else "<p class=\"muted\">Zero failures attributed.</p>"
    )

    regressed_set = set(diff.regressed_case_ids) if diff is not None else set()
    failed_count = sum(1 for r in report.results if not r.passed)
    ordered_results = sorted(
        report.results,
        key=lambda r: (r.passed, r.case_id not in regressed_set, r.case_id),
    )
    cards_html = "".join(
        _render_case_card(
            res,
            auto_open=(not res.passed and failed_count <= 5),
            is_regressed=(res.case_id in regressed_set),
        )
        for res in ordered_results
    )

    modes = sorted({r.failure_mode for r in report.results})
    mode_options = "".join(f"<option value=\"{_esc(m)}\">{_esc(m)}</option>" for m in modes)
    diff_html = _render_diff_section(diff) if diff is not None else ""

    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        f"<title>{_esc(title)} — {_esc(report.run_id)}</title>"
        f"<style>{_CSS}</style></head><body><div class=\"container\">"
        "<header><div>"
        f"<h1>{_esc(title)}</h1>"
        f"<div class=\"muted\">Run <code>{_esc(report.run_id)}</code> · "
        f"{_esc(report.timestamp_utc)} · Dataset: "
        f"<code>{_esc(report.dataset_path or 'inline')}</code></div>"
        f"</div><span class=\"pill {badge_cls}\">{badge_txt}</span></header>"
        "<section class=\"kpis\">"
        "<div class=\"kpi\"><div class=\"kpi-label\">Pass Rate</div>"
        f"<div class=\"kpi-val\">{report.overall_pass_rate:.1%}</div></div>"
        "<div class=\"kpi\"><div class=\"kpi-label\">Cases Passed</div>"
        f"<div class=\"kpi-val\">{report.passed_cases} / {report.total_cases}</div></div>"
        "<div class=\"kpi\"><div class=\"kpi-label\">p50 Latency</div>"
        f"<div class=\"kpi-val\">{_format_ms(report.p50_latency_ms)}</div></div>"
        "<div class=\"kpi\"><div class=\"kpi-label\">p95 Latency</div>"
        f"<div class=\"kpi-val\">{_format_ms(report.p95_latency_ms)}</div></div>"
        "<div class=\"kpi\"><div class=\"kpi-label\">Total Cost</div>"
        f"<div class=\"kpi-val\">${report.total_cost_usd:.4f}</div></div>"
        "</section>"
        f"{diff_html}"
        "<div class=\"two-col\">"
        f"<section class=\"panel\"><h2>Metric Summaries</h2>{metrics_panel}</section>"
        f"<section class=\"panel\"><h2>Failure Attribution</h2>{attr_panel}</section>"
        "</div>"
        "<section class=\"panel\"><h2>Case Explorer</h2>"
        "<div class=\"controls\">"
        "<button type=\"button\" class=\"active\" data-filter-status=\"all\">All</button>"
        "<button type=\"button\" data-filter-status=\"fail\">Failed</button>"
        "<button type=\"button\" data-filter-status=\"pass\">Passed</button>"
        "<select id=\"mode-filter\"><option value=\"all\">All modes</option>"
        f"{mode_options}</select>"
        "<input id=\"case-search\" type=\"search\" placeholder=\"Filter by case ID, tag, query\">"
        "<span id=\"visible-count\" class=\"muted\"></span>"
        "</div>"
        f"{cards_html}"
        "</section></div>"
        f"<script>{_SCRIPT}</script></body></html>\n"
    )


def write_html_report(
    report: EvalRunReport,
    path: str | Path,
    *,
    diff: RegressionDiff | None = None,
    title: str = "RAG & Agent Evaluation Report",
) -> Path:
    """Write a self-contained static HTML report to disk and return the output path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html_report(report, diff=diff, title=title), encoding="utf-8")
    return out

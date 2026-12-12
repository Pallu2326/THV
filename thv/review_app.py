"""Expert review interface (Section 4.4, "Expert panel and review protocol").

Shows the draft with missing clauses and flagged statements highlighted (when the
condition shows reports), and records: the decision d_e, edits, hallucination
dispositions (H_acc / H_rej), per-clause validity ratings (LVS), per-clause presence
ground truth (verifier confusion matrix), optional overall quality q (weight
calibration) and review time. Method names are hidden from reviewers."""
from __future__ import annotations

import hashlib
import html
import re
import time

from flask import Flask, redirect, render_template_string, request, url_for

from .review import DECISIONS, ReviewInput

CRITERIA = ["Statutory compliance", "Internal consistency", "Commercial reasonableness",
            "Absence of ambiguity"]

BASE = """<!doctype html><html><head><meta charset="utf-8"><title>THV review</title>
<style>
body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#222}
h1,h2{font-weight:600} table{border-collapse:collapse;width:100%} td,th{border-bottom:1px solid #ddd;padding:6px;text-align:left;vertical-align:top}
.draft{white-space:pre-wrap;background:#fafafa;border:1px solid #ddd;padding:16px;border-radius:6px;max-height:520px;overflow:auto}
mark.flag{background:#ffe08a} .missing{color:#b42318;font-weight:600} .ok{color:#067647}
.card{border:1px solid #ddd;border-radius:6px;padding:12px 16px;margin:16px 0}
textarea{width:100%;font:13px/1.4 ui-monospace,monospace} button{padding:8px 18px;font-size:15px}
small{color:#666}
</style></head><body>{{ body|safe }}</body></html>"""


def _highlight(text: str, statements: list[tuple[int, str]]) -> str:
    out = html.escape(text)
    for idx, s in statements:
        words = [re.escape(html.escape(w)) for w in s.split()]
        if not words:
            continue
        pat = re.compile(r"\s+".join(words))
        out = pat.sub(lambda m: f'<mark class="flag" title="flag {idx}">{m.group(0)}</mark>', out, count=1)
    return out


def needs_second_review(draft_id: int, rate: float = 0.10) -> bool:
    """Deterministic ~10% sample for inter-rater reliability."""
    return int(hashlib.sha256(str(draft_id).encode()).hexdigest(), 16) % 1000 < rate * 1000


def create_app(runner) -> Flask:
    app = Flask(__name__)
    store = runner.store

    @app.get("/")
    def index():
        reviewer = request.cookies.get("reviewer", "")
        pend = store.drafts(status="pending_review")
        second = []
        for d in store.drafts():
            if d["status"] == "pending_review" or not needs_second_review(d["draft_id"]):
                continue
            revs = store.reviews(d["draft_id"], primary_only=False)
            if len(revs) == 1 and revs[0]["reviewer"] != reviewer:
                second.append(d)
        rows = "".join(f'<tr><td><a href="{url_for("draft", draft_id=d["draft_id"])}">Draft {d["draft_id"]}</a></td>'
                       f'<td>{html.escape(store.case(d["case_id"])["contract_type"])}</td>'
                       f'<td>{d["iteration"]}</td></tr>' for d in pend)
        rows2 = "".join(f'<tr><td><a href="{url_for("draft", draft_id=d["draft_id"], second=1)}">Draft {d["draft_id"]}</a></td></tr>'
                        for d in second)
        body = (f"<h1>Drafts awaiting review ({len(pend)})</h1>"
                f"<table><tr><th>Draft</th><th>Type</th><th>Revision</th></tr>{rows}</table>"
                f"<h2>Second reviews for reliability ({len(second)})</h2><table>{rows2}</table>")
        return render_template_string(BASE, body=body)

    @app.get("/draft/<int:draft_id>")
    def draft(draft_id):
        d = store.draft(draft_id)
        case = store.case(d["case_id"])
        v, h = d["verification"], d["hallucination"]
        params = d.get("params") or {}
        show_v = bool(d["show_reports"]) and params.get("use_verification", True)
        show_h = bool(d["show_reports"]) and params.get("use_hallucination", True)
        flags = h.get("flagged", []) if show_h else []
        second = request.args.get("second") == "1"
        text = _highlight(d["output"], [(f["index"], f["statement"]) for f in flags])
        crit_hdr = "".join(f"<th>{c}<br><small>0–4</small></th>" for c in CRITERIA)
        clause_rows = ""
        for cid, name in zip(v["clause_ids"], v["clause_names"]):
            status = ""
            if show_v:
                status = ('<span class="ok">found</span>' if cid in v["verified"]
                          else '<span class="missing">MISSING</span>')
            sel = "".join(
                f'<td><select name="r_{cid}_{k}"><option value="">–</option>'
                + "".join(f"<option>{x}</option>" for x in range(5)) + "</select></td>"
                for k in range(4))
            clause_rows += (f"<tr><td>{html.escape(name)} {status}</td>"
                            f'<td><select name="gt_{cid}" required><option value="">–</option>'
                            f'<option value="1">present</option><option value="0">absent</option></select></td>{sel}</tr>')
        flag_rows = "".join(
            f'<tr><td>{f["index"]}</td><td>{html.escape(f["statement"])}</td>'
            f'<td><label><input type="radio" name="disp_{f["index"]}" value="acc" required> acceptable</label><br>'
            f'<label><input type="radio" name="disp_{f["index"]}" value="rej"> harmful</label></td></tr>'
            for f in flags)
        dec = "".join(f'<label><input type="radio" name="decision" value="{x}" required> {x}</label> &nbsp; '
                      for x in DECISIONS)
        body = f"""
<p><a href="/">&larr; queue</a></p>
<h1>Draft {draft_id} <small>({html.escape(case['contract_type'])}, {html.escape(case['jurisdiction'])}, revision {d['iteration']}{', second review' if second else ''})</small></h1>
<div class="card"><h2>Requirements</h2><div class="draft">{html.escape(case['requirements'])}</div></div>
<div class="card"><h2>Draft</h2><div class="draft">{text}</div></div>
<form method="post">
<input type="hidden" name="t0" value="{time.time()}"><input type="hidden" name="second" value="{int(second)}">
<div class="card"><h2>Mandatory clauses</h2>
<p><small>Mark whether each clause is actually present, and rate the ones that are present.</small></p>
<table><tr><th>Clause</th><th>Actually present?</th>{crit_hdr}</tr>{clause_rows}</table></div>
{'<div class="card"><h2>Flagged statements</h2><table><tr><th>#</th><th>Statement</th><th>Disposition</th></tr>' + flag_rows + '</table></div>' if flags else ''}
<div class="card"><h2>Edit the draft (for ApproveWithMod)</h2>
<textarea name="final_text" rows="16">{html.escape(d['output'])}</textarea>
<p>Comments / feedback for regeneration (used on Reject)</p><textarea name="comments" rows="3"></textarea></div>
<div class="card"><p>Overall quality (0–100, optional): <input type="number" name="quality_q" min="0" max="100" step="1"></p>
<p>Reviewer ID: <input name="reviewer" required value="{html.escape(request.cookies.get('reviewer', ''))}"></p>
<p>{dec}</p><button>Submit review</button></div></form>"""
        return render_template_string(BASE, body=body)

    @app.post("/draft/<int:draft_id>")
    def submit(draft_id):
        f = request.form
        d = store.draft(draft_id)
        ratings, gt = {}, {}
        for cid in d["verification"]["clause_ids"]:
            vals = [f.get(f"r_{cid}_{k}", "") for k in range(4)]
            if all(x != "" for x in vals):
                ratings[cid] = [int(x) for x in vals]
            if f.get(f"gt_{cid}", "") != "":
                gt[cid] = f[f"gt_{cid}"] == "1"
        disp = {k[5:]: v for k, v in f.items() if k.startswith("disp_")}
        q = f.get("quality_q", "").strip()
        minutes = (time.time() - float(f.get("t0", time.time()))) / 60.0
        rv = ReviewInput(reviewer=f["reviewer"].strip(), decision=f["decision"],
                         final_text=f.get("final_text"), comments=f.get("comments", ""),
                         dispositions=disp, ratings=ratings, gt_presence=gt,
                         quality_q=float(q) if q else None, minutes=round(minutes, 2),
                         is_primary=f.get("second") != "1")
        runner.submit_review(draft_id, rv)
        resp = redirect(url_for("index"))
        resp.set_cookie("reviewer", rv.reviewer, max_age=60 * 60 * 24 * 365)
        return resp

    return app

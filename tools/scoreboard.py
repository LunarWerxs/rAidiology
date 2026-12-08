"""The owner's scoreboard page: every score rAIdiology tracks against the best published one, as one HTML file.

The owner, 2026-11-06: "a basic running data set ... that can be occasionally updated to a small HTML file ... so I can
see where we stand ... like one of those benchmarks for an LLM that shows which ones we're losing on, which ones we're
winning on."

The data set is records/scoreboard.json: one item per line of the scores-to-beat table (CrAInium docs/VS_DOCTORS.md,
"Scores to beat", which stays the owner of every number and its source; the JSON names the doc version it was read
from), plus `latest`, the newest results not yet scored against a rival. This script only draws it: a self-contained
page (the data inline, no server, no network) that opens in a browser or in AgentHydra's chat.

  python tools/scoreboard.py                  writes work/scoreboard/index.html
  python tools/scoreboard.py --out PATH       writes it there
  python tools/scoreboard.py --check          checks the data set only (every item's fields and status), writes nothing
"""
import argparse
import datetime as dt
import html
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "records", "scoreboard.json")
OUT = os.path.join(ROOT, "work", "scoreboard", "index.html")

# A status from the table, the word the page shows, and the tally card it counts in.
STATUS = {
    "beaten": ("Beaten", "win"),
    "ahead-unfair": ("Ahead, not a fair fight", "ahead"),
    "level": ("Level", "level"),
    "behind": ("Behind", "loss"),
    "started": ("Not comparable yet", "open"),
    "not-started": ("Not comparable yet", "open"),
    "cannot-score": ("Not comparable yet", "open"),
    "own-floor": ("No rival yet", "none"),
}
CARDS = [
    ("win", "Beaten", "Better than the best published score on the same scans"),
    ("ahead", "Ahead, not a fair fight", "Ahead, but the rival read other patients"),
    ("level", "Level", "Inside the rival's range"),
    ("loss", "Behind", "Under the best published score"),
    ("open", "Not comparable yet", "Started or waiting, no fair number yet"),
    ("none", "No rival yet", "Nobody has published this one: our own floor"),
]
FAIR = {"yes": "Same scans", "same-dataset": "Same dataset, other patients", "no": "Other patients", "own": "Our own split"}
FIELDS = ("id", "area", "measure", "ours", "rungs", "higher_better", "fair", "status", "status_words", "unit")

# What exists beside ours (the owner, 2026-11-07: "I'm asking you about what exists, what's available, what doesn't
# exist. Do mine beat things?"): every free or sold rival, whether a company may put it in a product, and the
# head-to-head on our own test scans once it has run. `shippable` is the word and chip; `h2h.verdict` is win, tie or loss.
SHIP = {"yes": ("May ship", "win"), "no": ("May not ship", "loss"), "unclear": ("Unclear", "level"),
        "copyleft": ("Only if you publish your code", "level"), "paid": ("Only with a paid licence", "level"),
        "sold": ("Sold product", "open"), "none": ("No download", "open")}
KIND = {"free": "free", "sold": "sold", "dataset": "data set"}
H2H = {"win": ("Ours wins", "win"), "tie": ("Tie", "level"), "loss": ("Theirs wins", "loss")}
RIVAL_FIELDS = ("area", "name", "kind", "what", "shippable", "licence", "source", "checked")


def problems(d):
    """What is wrong with the data set, as lines; empty when it is whole."""
    out = []
    areas = d.get("areas", {})
    seen = set()
    for i, it in enumerate(d.get("items", [])):
        name = it.get("id", "item %d" % i)
        for f in FIELDS:
            if f not in it:
                out.append("%s: no %s" % (name, f))
        if it.get("status") not in STATUS:
            out.append("%s: unknown status %r" % (name, it.get("status")))
        if it.get("area") not in areas:
            out.append("%s: area %r is not in areas" % (name, it.get("area")))
        if it.get("fair") not in FAIR:
            out.append("%s: unknown fair %r" % (name, it.get("fair")))
        if name in seen:
            out.append("%s: id used twice" % name)
        seen.add(name)
        for r in it.get("rungs", []):
            if not isinstance(r.get("value"), (int, float)):
                out.append("%s: a rung with no number" % name)
    if not d.get("items"):
        out.append("no items")
    for i, r in enumerate(d.get("rivals", [])):
        name = r.get("name", "rival %d" % i)
        for f in RIVAL_FIELDS:
            if f not in r:
                out.append("rival %s: no %s" % (name, f))
        if r.get("area") not in areas:
            out.append("rival %s: area %r is not in areas" % (name, r.get("area")))
        if r.get("shippable") not in SHIP:
            out.append("rival %s: unknown shippable %r" % (name, r.get("shippable")))
        if r.get("kind") not in KIND:
            out.append("rival %s: unknown kind %r" % (name, r.get("kind")))
        h = r.get("h2h")
        if h and h.get("verdict") not in H2H:
            out.append("rival %s: unknown head-to-head verdict %r" % (name, h.get("verdict")))
    return out


def rivals(d):
    """The 'what exists' section: one table of every rival, grouped by kind of scan, with the head-to-head if run."""
    areas = d["areas"]
    rs = d.get("rivals", [])
    if not rs:
        return ""
    rows = []
    for a, aname in areas.items():
        mine = [r for r in rs if r["area"] == a]
        for j, r in enumerate(mine):
            word, cls = SHIP[r["shippable"]]
            h = r.get("h2h")
            if h:
                hw, hc = H2H[h["verdict"]]
                h2h = '<span class="chip %s">%s</span><span class="sw">%s</span>' % (hc, hw, html.escape(h.get("words", "")))
            else:
                h2h = '<span class="sw">%s</span>' % html.escape(r.get("h2h_note", "Not run on our scans"))
            head = '<td class="rarea" rowspan="%d">%s</td>' % (len(mine), html.escape(aname)) if j == 0 else ""
            rows.append('<tr>%s<td class="what"><b>%s</b><span>%s</span><span class="rsrc">%s, checked %s</span></td>'
                        '<td class="rwhat">%s</td><td><span class="chip %s">%s</span><span class="sw">%s</span></td>'
                        '<td>%s</td></tr>'
                        % (head, html.escape(r["name"]), KIND[r["kind"]], html.escape(r["source"]),
                           html.escape(r["checked"]), html.escape(r["what"]), cls, word, html.escape(r["licence"]), h2h))
    # Folded and last (the owner, 2026-11-07: "everything above the spine MRI on the HTML page is a little bit verbose").
    return ('<details class="rivals"><summary>What exists beside ours: %d free and sold rivals</summary><table class="scores">'
            '<thead><tr><th>Kind of scan</th><th>Rival</th><th>What it is</th><th>May a company put it in a product?</th>'
            '<th>On our test scans</th></tr></thead><tbody>%s</tbody></table></details>' % (len(rs), "".join(rows)))


def scale(it):
    """The bar scale's top for an item, or None when bars would mislead (no number of ours, or a distance)."""
    u = it.get("unit", "")
    vals = [v for v in [it.get("ours")] + [r["value"] for r in it.get("rungs", [])] if isinstance(v, (int, float))]
    if not vals:
        return None
    if "100" in u:
        return 100.0
    if "0-1" in u:
        return 1.0
    return max(vals) * 1.15


def fmt(v, unit):
    if v is None:
        return "&ndash;"
    if "0-1" in unit:
        return "%.3f" % v
    if abs(v) >= 10:
        return ("%.1f" % v).rstrip("0").rstrip(".")
    return "%.2f" % v


def gap(it):
    """Ours against the best rung, signed so that plus is good; None without both numbers."""
    ours, rungs = it.get("ours"), [r["value"] for r in it.get("rungs", [])]
    if ours is None or not rungs or it.get("bars") is False:
        return None
    best = max(rungs) if it.get("higher_better", True) else min(rungs)
    return (ours - best) if it.get("higher_better", True) else (best - ours)


def pct(it):
    """The gap to the best rival as a share of the rival's number, in percent, plus is good; None without both numbers.
    The owner (2026-11-06): "maybe the percentage behind is important more than the actual exact number. So if we're
    1% behind, that's not really big deal.\""""
    g = gap(it)
    if g is None:
        return None
    best = max(r["value"] for r in it["rungs"]) if it.get("higher_better", True) else min(r["value"] for r in it["rungs"])
    if not it.get("higher_better", True) and "100" in it.get("unit", ""):
        # A share of 100 where lower is better (4 discs in 100 two grades off, against 1) reads as its other side, 96
        # against 99 within one grade: 3% behind, where 4 against 1 would say 300%.
        best = 100.0 - best
    return 100.0 * g / abs(best) if best else None


# How far from the best rival a row sits, by percent: the colour of its bar, its gap and a behind or level chip.
BANDS = [
    ("lead", "5% or more ahead", "#3fb950"),
    ("ahead", "Ahead, under 5%", "#7ee2b8"),
    ("close", "Within 2% behind", "#c3e88d"),
    ("near", "2 to 5% behind", "#e3b341"),
    ("off", "5 to 10% behind", "#f0883e"),
    ("far", "Over 10% behind", "#f85149"),
]
BAND_COLOR = dict((k, c) for k, _, c in BANDS)


def band(p):
    if p is None:
        return None
    if p >= 5:
        return "lead"
    if p > 0:
        return "ahead"
    if p >= -2:
        return "close"
    if p >= -5:
        return "near"
    if p >= -10:
        return "off"
    return "far"


def bars(it):
    top = scale(it)
    if it.get("bars") is False:
        # Ours and the rival's are in different units (pixels against millimetres): numbers only, no bars to compare.
        unit = it.get("unit", "")
        return '<div class="nobar">ours %s; %s (not the same unit, so no bars)</div>' % (
            fmt(it.get("ours"), unit), "; ".join("%s %s" % (html.escape(r["who"]), fmt(r["value"], "")) for r in it.get("rungs", [])))
    if top is None or it.get("ours") is None:
        return '<div class="nobar">%s</div>' % ("no number of ours yet" if it.get("ours") is None else "")
    unit = it.get("unit", "")
    b = band(pct(it))
    rows = [("ours", "Ours", it["ours"])] + [("rival", r["who"], r["value"]) for r in it.get("rungs", [])]
    out = []
    for kind, who, v in rows:
        w = max(1.5, min(100.0, 100.0 * v / top))
        # Our bar takes the colour of how far from the best rival we sit; with no rival it keeps the plain blue.
        colour = ";background:%s" % BAND_COLOR[b] if kind == "ours" and b else ""
        out.append('<div class="bar %s"><span class="who" title="%s">%s</span><span class="track"><span class="fill" '
                   'style="width:%.1f%%%s"></span></span><span class="v">%s</span></div>'
                   % (kind, html.escape(who), html.escape(who), w, colour, fmt(v, unit)))
    if not it.get("higher_better", True):
        out.append('<div class="lower">lower is better</div>')
    return "".join(out)


def row(it, areas):
    word, card = STATUS[it["status"]]
    g = gap(it)
    p = pct(it)
    b = band(p)
    unit = it.get("unit", "")
    if g is None:
        gtxt = "&ndash;"
    else:
        raw = "%+.3f" % g if "0-1" in unit else "%+.1f" % g
        gtxt = '<b style="color:%s">%+.1f%%</b><span>%s</span>' % (BAND_COLOR[b], p, raw)
    # A behind or level chip wears the band's colour, so a row 1% behind does not read as red as one 30% behind.
    chip_style = ' style="color:%s;border-color:%s55;background:%s1f"' % ((BAND_COLOR[b],) * 3) if (
        b and card in ("loss", "level")) else ""
    sw = it.get("status_words", "")
    if sw.strip().lower() == word.lower():
        sw = ""
    ivl = ""
    if it.get("ours_low") is not None and it.get("ours_high") is not None:
        ivl = '<span class="ivl">%s to %s</span>' % (fmt(it["ours_low"], unit), fmt(it["ours_high"], unit))
    return ('<tr data-s="%s" data-b="%s" data-a="%s"><td class="what"><b>%s</b><span>%s%s</span></td><td class="bars">%s%s</td>'
            '<td class="gap">%s</td><td class="fair">%s</td><td><span class="chip %s"%s>%s</span>'
            '<span class="sw">%s</span></td></tr>'
            % (card, b or "", html.escape(it["area"]), html.escape(it["measure"]), html.escape(unit),
               (" &middot; as of " + html.escape(it["as_of"])) if it.get("as_of") else "", bars(it), ivl, gtxt,
               FAIR.get(it["fair"], it["fair"]), card, chip_style, word, html.escape(sw)))


def hrs(h):
    """Hours as a person reads them: whole hours from 10 up, one decimal below."""
    return ("%.0f" if h >= 10 else "%.1f") % h


def page(d, now):
    areas = d["areas"]
    items = d["items"]
    counts = {c[0]: 0 for c in CARDS}
    for it in items:
        counts[STATUS[it["status"]][1]] += 1
    total = len(items)
    cards = "".join('<button class="card %s" data-s="%s"><span class="lbl">%s</span><span class="num">%d</span>'
                    '<span class="sub">%s</span></button>' % (k, k, lbl, counts[k], sub) for k, lbl, sub in CARDS)
    order = {"win": 0, "ahead": 1, "level": 2, "loss": 3, "open": 4, "none": 5}
    bcount = dict((k, 0) for k, _, _ in BANDS)
    for it in items:
        b = band(pct(it))
        if b:
            bcount[b] += 1
    bands = "".join('<button class="band" data-b="%s" style="--c:%s"><span class="num">%d</span><span class="lbl">%s</span>'
                    '</button>' % (k, c, bcount[k], lbl) for k, lbl, c in BANDS)
    sections = []
    for a, name in areas.items():
        # Best gap first, rows with no number of ours or no rival last.
        its = sorted((it for it in items if it["area"] == a),
                     key=lambda it: (pct(it) is None, -(pct(it) or 0), order[STATUS[it["status"]][1]]))
        if not its:
            continue
        tally = {}
        for it in its:
            k = STATUS[it["status"]][1]
            tally[k] = tally.get(k, 0) + 1
        t = " ".join('<span class="mini %s">%d %s</span>' % (k, n, dict((c[0], c[1]) for c in CARDS)[k].split(",")[0].lower())
                     for k, n in sorted(tally.items(), key=lambda kv: order[kv[0]]))
        e = d.get("effort", {}).get(a)
        # The owner (2026-11-07): "maybe go update your goddamn spreadsheet to know how many hours we've actually put
        # into this", then "actual hours spent. On GPU per model. That's what the whole hours I was asking about": each
        # kind of scan shows its graphics-card hours (effort_note says how they are counted) beside its scores.
        # Clock time, card time and standard compute are kept apart (the owner, 2026-11-07: "Are they multiplied..
        # keep those separate.. Running total of some kind of standardized ... Gpu compute ... Also track actual
        # time?"). tools/gpu_compute.py owns the count; this only draws it.
        g = (e or {}).get("gpu")
        etxt = ""
        if g:
            parts = ["%s h on the clock" % hrs(g["clock_hours"]),
                     "%s card-hours (%s yours%s)" % (
                         hrs(g["card_hours"]), hrs(g["card_hours_pc"]),
                         ", %s cloud" % hrs(g["card_hours_cloud"]) if g["card_hours_cloud"] >= 0.1 else ""),
                     "%s h of your card's compute" % hrs(g["std_hours"])]
            if g["cards_at_once"] > 1:
                parts.append("up to %d cards at once" % g["cards_at_once"])
            if g.get("cloud_usd", 0) >= 0.5:
                parts.append("$%.0f cloud" % g["cloud_usd"])
            etxt = '<span class="eff">%s</span>' % " · ".join(parts)
        sections.append('<section data-a="%s"><h3>%s <span class="tally">%s</span>%s</h3><table class="scores"><thead><tr>'
                        '<th>What is measured</th><th>Ours against the best published</th><th>Gap to the best</th>'
                        '<th>Fair fight?</th><th>Status</th></tr></thead><tbody>%s</tbody></table></section>'
                        % (html.escape(a), html.escape(name), t, etxt, "".join(row(it, areas) for it in its)))
    latest = "".join('<li><b>%s</b> %s <span class="when">%s</span></li>'
                     % (html.escape(x["what"]), html.escape(x["result"]), html.escape(x.get("date", "")))
                     for x in d.get("latest", []))
    src = d.get("source", {})
    csv_rows = [["area", "measure", "unit", "ours", "best published", "held by", "gap", "gap %", "fair fight", "status"]]
    for it in items:
        best = None
        if it.get("rungs"):
            best = (max if it.get("higher_better", True) else min)(it["rungs"], key=lambda r: r["value"])
        g, p = gap(it), pct(it)
        csv_rows.append([areas[it["area"]], it["measure"], it.get("unit", ""), "" if it.get("ours") is None else it["ours"],
                         "" if best is None else best["value"], "" if best is None else best["who"],
                         "" if g is None else round(g, 4), "" if p is None else round(p, 1), FAIR.get(it["fair"], ""),
                         STATUS[it["status"]][0]])
    csv = "\n".join(",".join('"%s"' % str(c).replace('"', '""') for c in r) for r in csv_rows)
    # Behind is split by how far (the owner, 2026-11-07: "some of them are one fucking percent. It's not a fucking loss.
    # That's a, 'I need a few more fucking hours'").
    behind_split = ("<b>%d</b> ahead of the world's best, <b>%d</b> within 2%% of it, %d within 5%%, %d within 10%%, "
                    "%d more than 10%% behind" % (bcount["lead"] + bcount["ahead"], bcount["close"], bcount["near"],
                                                bcount["off"], bcount["far"]))
    effort_total = ""
    gt = d.get("gpu_totals")
    if gt:
        effort_total = ("Training ran <b>%s hours</b> on the clock. Graphics cards gave it %s card-hours: %s from your "
                        "card, %s from cloud cards. That is <b>%s hours of your card's compute</b> (%s petaFLOP-hours). "
                        % (hrs(gt["clock_hours"]), hrs(gt["card_hours"]), hrs(gt["pc_card_hours"]),
                           hrs(gt["cloud_card_hours"]), hrs(gt["std_hours"]), "%.1f" % gt["pflop_hours"]))
    return TEMPLATE % {
        "behind_split": behind_split,
        "effort_total": effort_total,
        "rivals": rivals(d),
        "bands": bands,
        "cards": cards,
        "sections": "".join(sections),
        "latest": latest or "<li>none</li>",
        "total": total,
        "beaten": counts["win"],
        "behind": counts["loss"],
        "gen": now.strftime("%Y-%m-%d %H:%M"),
        "src": html.escape("%s, version %s, read %s" % (src.get("doc", ""), src.get("version", ""), src.get("read", ""))),
        "csv": json.dumps(csv),
    }


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rAIdiology scoreboard: every score against the best published</title>
<style>
:root{--bg:#0b0d10;--surface:#12151b;--elev:#171c24;--border:#232936;--sub:#1a1f29;--text:#e2e8f0;--muted:#8b9bb4;--dim:#546277;--loss:#f85149;--level:#e3b341;--win:#3fb950;--ahead:#7ee2b8;--open:#94a3b8;--none:#7dd3fc;--accent:#38bdf8;--sans:'Plus Jakarta Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;--mono:'JetBrains Mono','Cascadia Mono',Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:13px}
header{display:flex;align-items:center;gap:14px;padding:14px 28px;border-bottom:1px solid var(--sub)}
.logo{width:30px;height:30px;border-radius:6px;background:#0284c7;display:grid;place-items:center;font-weight:800;color:#fff}
header h1{font-size:15px;margin:0}
header .grow{flex:1}
.btn{background:var(--elev);border:1px solid #3b465c;color:var(--text);border-radius:6px;padding:7px 12px;font-size:12.5px;cursor:pointer}
.btn:hover{border-color:var(--accent)}
main{padding:22px 28px 40px;max-width:1280px}
h2{font-size:18px;margin:0 0 4px}
.lead{color:var(--muted);margin:0 0 16px;font-size:12.5px;line-height:1.6}
.lead b{color:var(--text)}
.cards{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px;text-align:left;color:var(--text);cursor:pointer;font-family:var(--sans)}
.card:hover,.card.active{border-color:var(--accent)}
.card .lbl{display:block;font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);font-weight:700}
.card .num{display:block;font-size:26px;font-weight:800;margin:6px 0 2px;font-family:var(--mono)}
.card .sub{display:block;font-size:11px;color:var(--muted)}
.card.win .num{color:var(--win)}.card.ahead .num{color:var(--ahead)}.card.level .num{color:var(--level)}.card.loss .num{color:var(--loss)}.card.open .num{color:var(--open)}.card.none .num{color:var(--none)}
.latest{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:12px 16px;margin-bottom:18px}
.latest h3{margin:0 0 6px;font-size:13px}
.latest ul{margin:0;padding-left:18px;line-height:1.7;color:var(--muted)}
.latest b{color:var(--text)}
.when{font-family:var(--mono);font-size:11px;color:var(--dim)}
section{background:var(--surface);border:1px solid var(--border);border-radius:8px;margin-bottom:16px;overflow:hidden}
section h3{margin:0;padding:11px 14px;font-size:14px;border-bottom:1px solid var(--border);display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.tally{display:flex;gap:6px;flex-wrap:wrap}
.mini{font-size:10.5px;font-weight:600;padding:2px 7px;border-radius:4px;border:1px solid var(--border);font-family:var(--mono)}
.mini.win{color:var(--win)}.mini.ahead{color:var(--ahead)}.mini.level{color:var(--level)}.mini.loss{color:var(--loss)}.mini.open{color:var(--open)}.mini.none{color:var(--none)}
table.scores{width:100%%;border-collapse:collapse}
.scores th{text-align:left;font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);padding:8px 14px;border-bottom:1px solid var(--border)}
.scores td{padding:10px 14px;border-bottom:1px solid var(--sub);vertical-align:middle}
.scores tr:last-child td{border-bottom:0}
.what{width:26%%}
.what b{font-weight:600;display:block;line-height:1.35}
.what span{font-family:var(--mono);font-size:10.5px;color:var(--dim)}
.bars{width:42%%}
.bar{display:grid;grid-template-columns:150px 1fr 58px;gap:8px;align-items:center;margin:2px 0}
.bar .who{font-size:11px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.bar.ours .who{color:var(--accent);font-weight:700}
.track{height:10px;background:var(--elev);border-radius:3px;overflow:hidden}
.fill{display:block;height:100%%;background:#475569;border-radius:3px}
.bar.ours .fill{background:var(--accent)}
.bar .v{font-family:var(--mono);font-size:11.5px;text-align:right}
.bar.ours .v{color:var(--accent);font-weight:700}
.ivl{display:block;font-family:var(--mono);font-size:10px;color:var(--dim);margin-left:158px}
.lower{font-size:10px;color:var(--dim);margin-left:158px}
.nobar{color:var(--dim);font-size:11px}
.gap{font-family:var(--mono);font-size:12.5px;white-space:nowrap}
.gap b{display:block;font-size:14px}
.gap span{display:block;font-size:10.5px;color:var(--dim)}
.bandh{font-size:12px;margin:0 0 8px;color:var(--text)}
.bandh span{font-weight:400;color:var(--dim);font-size:11px}
.bands{display:grid;grid-template-columns:repeat(6,1fr);gap:10px;margin-bottom:18px}
.band{background:var(--surface);border:1px solid var(--border);border-top:4px solid var(--c);border-radius:8px;padding:10px 12px;text-align:left;color:var(--text);cursor:pointer;font-family:var(--sans)}
.band:hover,.band.active{border-color:var(--c)}
.band .num{display:block;font-size:24px;font-weight:800;font-family:var(--mono);color:var(--c)}
.band .lbl{display:block;font-size:11px;color:var(--muted);margin-top:2px}
.fair{font-size:11.5px;color:var(--muted)}
.chip{display:inline-block;font-size:11px;font-weight:600;padding:3px 9px;border-radius:5px;border:1px solid var(--border);white-space:nowrap}
.chip.win{color:var(--win);border-color:rgba(63,185,80,.35);background:rgba(63,185,80,.12)}
.chip.ahead{color:var(--ahead);border-color:rgba(126,226,184,.3);background:rgba(126,226,184,.08)}
.chip.level{color:var(--level);border-color:rgba(227,179,65,.35);background:rgba(227,179,65,.12)}
.chip.loss{color:var(--loss);border-color:rgba(248,81,73,.35);background:rgba(248,81,73,.12)}
.chip.open{color:var(--open)}.chip.none{color:var(--none)}
.sw{display:block;font-size:10.5px;color:var(--dim);margin-top:4px;max-width:220px}
.note{color:var(--dim);font-size:11px;line-height:1.6}
.eff{margin-left:auto;font-size:11px;font-weight:500;color:var(--muted)}
details.rivals{background:var(--surface);border:1px solid var(--border);border-radius:8px;margin-bottom:16px;overflow:hidden}
details.rivals summary{padding:11px 14px;font-size:14px;font-weight:700;cursor:pointer}
details.rivals[open] summary{border-bottom:1px solid var(--border)}
.rivals .rarea{font-weight:700;font-size:12px;width:12%%;border-right:1px solid var(--sub)}
.rivals .rwhat{color:var(--muted);font-size:11.5px;line-height:1.45;width:24%%}
.rivals .what span.rsrc{display:block;font-family:var(--sans);font-size:10.5px;color:var(--dim);margin-top:3px;word-break:break-word}
@media(max-width:900px){.cards,.bands{grid-template-columns:repeat(3,1fr)}.what{width:auto}.bar{grid-template-columns:96px 1fr 50px}.ivl,.lower{margin-left:104px}}
</style>
</head>
<body>
<header><div class="logo">R</div><h1>rAIdiology scoreboard</h1><div class="grow"></div>
<button class="btn" id="dl">&#8681; Download spreadsheet (.csv)</button></header>
<main>
<h2>Where we stand against the world's best</h2>
<p class="lead"><b>%(total)d</b> tests across seven kinds of scan. %(effort_total)s</p>
<div class="bands">%(bands)s</div>
<div class="latest"><h3>Newest</h3><ul>%(latest)s</ul></div>
%(sections)s
%(rivals)s
<p class="note">Updated %(gen)s from %(src)s. Every rival's number was read at its source; a row's status is the table's own,
and a row with two views counts by its weaker one. Almost every answer key is one doctor's reading, so no number here can show
a reader beating doctors: only a reader study could.</p>
</main>
<script>
const CSV=%(csv)s;
document.getElementById('dl').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([CSV],{type:'text/csv'}));a.download='raidiology-scores.csv';a.click()};
let pick='',key='';
function show(k,v){[pick,key]=pick===v&&key===k?['','']:[v,k];
 document.querySelectorAll('.card,.band').forEach(x=>x.classList.toggle('active',!!pick&&x.dataset[key]===pick));
 document.querySelectorAll('tbody tr').forEach(r=>r.style.display=!pick||r.dataset[key]===pick?'':'none');
 document.querySelectorAll('section').forEach(s=>s.style.display=[...s.querySelectorAll('tbody tr')].some(r=>r.style.display!=='none')?'':'none')}
document.querySelectorAll('.card').forEach(c=>c.onclick=()=>show('s',c.dataset.s));
document.querySelectorAll('.band').forEach(c=>c.onclick=()=>show('b',c.dataset.b));
</script>
</body>
</html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default=OUT)
    p.add_argument("--data", default=DATA)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    with open(a.data, encoding="utf-8") as fh:
        d = json.load(fh)
    bad = problems(d)
    if bad:
        print("scoreboard data set has %d problem(s):" % len(bad))
        for b in bad:
            print("  " + b)
        return 1
    if a.check:
        print("scoreboard data set ok: %d items" % len(d["items"]))
        return 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    text = page(d, dt.datetime.now())
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print("wrote %s (%d items, %d bytes)" % (a.out, len(d["items"]), len(text.encode("utf-8"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())

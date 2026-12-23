"""Weekly / monthly PDF for family and doctor, built from the memory's event log.

    python3 -m yaad.report memory.db weekly|monthly out.pdf [--end YYYY-MM-DD] [--simulated]

An observational log of everyday behaviour at home, not a diagnosis. Charts: matplotlib; PDF: ReportLab.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import sys
from collections import Counter, defaultdict

from .memory import Memory


def collect(m: Memory, start: float, end: float):
    ev = [(r["ts"], r["kind"], json.loads(r["data"] or "{}"))
          for r in m.q("SELECT ts, kind, data FROM events WHERE ts>=? AND ts<? ORDER BY ts", start, end)]
    days = defaultdict(Counter)
    hours, objects = Counter(), Counter()
    s = Counter()
    active = set()                                     # days Yaad was running (any event at all)
    for ts, kind, d in ev:
        day = dt.date.fromtimestamp(ts).isoformat()
        active.add(day)
        if kind == "question":
            days[day]["questions"] += 1
            hours[dt.datetime.fromtimestamp(ts).hour] += 1
        elif kind == "repeat_question":
            days[day]["repeats"] += 1
            days[day]["questions"] += 1
            hours[dt.datetime.fromtimestamp(ts).hour] += 1
        elif kind == "object_question":
            days[day]["lost_objects"] += 1
            objects[d.get("object", "?")] += 1
        elif kind == "who_is_this":
            days[day]["who_is_this"] += 1
            if d.get("family"):
                days[day]["family_not_recognised"] += 1
        elif kind == "wake":
            s["wakes"] += 1
            if d.get("addressed") is False or d.get("keep") is False:
                s["wake_dismissed"] += 1
        elif kind in ("reminder_proposed", "object_proposed", "cctv_search", "person_seen"):
            s[kind] += 1
    n_days = max(1, round((end - start) / 86400))
    tot = Counter()
    for c in days.values():
        tot.update(c)
    # per day = per day Yaad was running: days it was off are not days without questions
    return {"days": dict(days), "hours": dict(hours), "objects": objects.most_common(6), "totals": dict(tot),
            "per_day": {k: round(v / max(1, len(active)), 1) for k, v in tot.items()}, "system": dict(s),
            "n_days": n_days, "active_days": len(active)}


def chart_daily(data, start, n_days):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [(dt.date.fromtimestamp(start) + dt.timedelta(days=i)).isoformat() for i in range(n_days)]
    fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=150)
    for key, name, color in (("questions", "Questions", "#3b6ea5"), ("repeats", "Repeated questions", "#d1495b"),
                             ("lost_objects", "Lost-object questions", "#edae49")):
        ax.plot(range(n_days), [data["days"].get(d, {}).get(key, 0) for d in labels], marker="o", ms=3, lw=1.6,
                label=name, color=color)
    step = max(1, n_days // 8)
    ax.set_xticks(range(0, n_days, step), [labels[i][5:] for i in range(0, n_days, step)], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax.set_ylabel("per day", fontsize=7)
    return _png(fig)


def chart_hours(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 2.0), dpi=150)
    ax.bar(range(24), [data["hours"].get(h, 0) for h in range(24)], color="#3b6ea5")
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)], fontsize=7)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("questions", fontsize=7)
    ax.set_xlabel("hour of day", fontsize=7)
    return _png(fig)


def _png(fig):
    import matplotlib.pyplot as plt
    b = io.BytesIO()
    fig.tight_layout()
    fig.savefig(b, format="png")
    plt.close(fig)
    b.seek(0)
    return b


def change(now, before, key):
    a, b = now["per_day"].get(key, 0), before["per_day"].get(key, 0)
    if before.get("active_days", 0) < before["n_days"] / 2:      # mostly no data earlier: nothing to compare
        return "—"
    if b < 1:                     # percentages of a tiny base mislead (0.3 -> 1.3 a day reads as +333%)
        return "—" if a == b else ("up" if a > b else "down")
    pct = round(100 * (a - b) / b)
    return f"{'+' if pct > 0 else ''}{pct}%"


def build(m: Memory, patient: dict, kind: str, end: dt.date, out_path: str, simulated=False):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    days = 7 if kind == "weekly" else 30
    e = dt.datetime.combine(end + dt.timedelta(days=1), dt.time()).timestamp()
    s = e - days * 86400
    now, before = collect(m, s, e), collect(m, s - days * 86400, s)
    st = getSampleStyleSheet()
    small = st["BodyText"].clone("small", fontSize=8, leading=10, textColor=colors.HexColor("#555555"))
    doc = SimpleDocTemplate(out_path, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=12 * mm)
    period = f"{dt.date.fromtimestamp(s).isoformat()} to {end.isoformat()}"
    flow = [Paragraph(f"Yaad {kind} report: {patient['name']}", st["Title"]),
            Paragraph(f"{period} &nbsp;·&nbsp; {now['n_days']} days &nbsp;·&nbsp; generated "
                      f"{dt.date.today().isoformat()}", small),
            Paragraph("Observational log of everyday behaviour at home, for the doctor to interpret. "
                      "<b>Not a diagnosis.</b>" + (" <b>Built from simulated data for demonstration.</b>" if simulated else ""),
                      small), Spacer(1, 4 * mm)]
    rows = [["", "per day (this period)", "previous period", "change"]]
    for key, label in (("questions", "Questions asked"), ("repeats", "Same question repeated"),
                       ("lost_objects", "Asked where an object is"), ("who_is_this", "Asked 'who is this?'"),
                       ("family_not_recognised", "…about close family")):
        thin = before.get("active_days", 0) < before["n_days"] / 2
        rows.append([label, now["per_day"].get(key, 0), "—" if thin else before["per_day"].get(key, 0) or "—",
                     change(now, before, key)])
    t = Table(rows, colWidths=[62 * mm, 38 * mm, 34 * mm, 24 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#555555")),
                           ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.grey), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    flow += [t, Spacer(1, 4 * mm), Paragraph("Day by day", st["Heading4"]),
             Image(chart_daily(now, s, now["n_days"]), width=180 * mm, height=65 * mm),
             Paragraph("When questions come (confusion by time of day)", st["Heading4"]),
             Image(chart_hours(now), width=180 * mm, height=50 * mm)]
    peak = max(now["hours"], key=now["hours"].get) if now["hours"] else None
    notes = []
    if now["active_days"] < now["n_days"]:
        notes.append(f"Yaad was running on {now['active_days']} of the {now['n_days']} days; figures are per day it ran.")
    if before.get("active_days", 0) < before["n_days"] / 2:
        notes.append("Not enough data from the previous period to compare yet.")
    if peak is not None:
        late = sum(v for h, v in now["hours"].items() if 16 <= h <= 21)
        share = round(100 * late / max(1, sum(now["hours"].values())))
        notes.append(f"Busiest hour: {peak:02d}:00. {share}% of questions came between 16:00 and 22:00.")
    if now["objects"]:
        notes.append("Most asked-for objects: " + ", ".join(f"{o} ({n})" for o, n in now["objects"]) + ".")
    sy = now["system"]
    notes.append(f"Yaad woke {sy.get('wakes', 0)} times; {sy.get('wake_dismissed', 0)} were not meant for it and were "
                 f"dropped. Suggested for the family to approve: {sy.get('reminder_proposed', 0)} reminder(s), "
                 f"{sy.get('object_proposed', 0)} new object(s).")
    flow += [Paragraph("Notes", st["Heading4"])] + [Paragraph("• " + n, st["BodyText"]) for n in notes]
    doc.build(flow)
    return now


if __name__ == "__main__":
    db, kind, out = sys.argv[1:4]
    end = dt.date.fromisoformat(sys.argv[sys.argv.index("--end") + 1]) if "--end" in sys.argv else dt.date.today()
    mem = Memory(db)
    patient = json.loads(mem.q("SELECT data FROM events WHERE kind='patient' ORDER BY ts DESC LIMIT 1")[0]["data"]) \
        if mem.q("SELECT 1 FROM events WHERE kind='patient'") else {"name": "Patient"}
    print(json.dumps(build(mem, patient, kind, end, out, "--simulated" in sys.argv)["per_day"]))

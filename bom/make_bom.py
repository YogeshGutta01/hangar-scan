"""Build the BOM PDF in the layout of GMR's sample BOM.
Run: python bom/make_bom.py        -> bom/bom.pdf from bom.csv + writeup.md (3 scanners)
     python bom/make_bom.py 2      -> bom/bom_2scanners.pdf from bom_2scanners.csv + writeup_2scanners.md"""
import csv, pathlib, datetime, sys
from reportlab.lib.pagesizes import landscape, A3
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer

HERE = pathlib.Path(__file__).parent
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "3"
SUFFIX = "" if VARIANT == "3" else "_2scanners"
INTRO = {
    "3": "Six overhead Livox Mid-360 lidars find the object. Three Leica RTC360 laser scanners do the scanning: "
         "two on MiR600 ground units with Ewellix LIFTKIT lift columns, one hung upside down on the hangar crane. ",
    "2": "Lower-cost variant. Six overhead Livox Mid-360 lidars find the object. Two Leica RTC360 laser scanners do the "
         "scanning: one on a MiR600 ground unit with an Ewellix LIFTKIT lift column, one hung upside down on the hangar crane. ",
}[VARIANT]
rows = list(csv.DictReader(open(HERE / f"bom{SUFFIX}.csv")))
money = lambda v: f"${v:,.0f}"
pt = sum(int(r["qty"]) * float(r["unit"]) for r in rows)
lo = sum(int(r["qty"]) * float(r["unit_low"]) for r in rows)
hi = sum(int(r["qty"]) * float(r["unit_high"]) for r in rows)
nopub = [r for r in rows if r["basis"] in ("quote required", "estimate")]
nopub_val = sum(int(r["qty"]) * float(r["unit"]) for r in nopub)

def summary():
    print(f"Point estimate {money(pt)}  range {money(lo)} to {money(hi)}  lines {len(rows)}  "
          f"no public price {len(nopub)} lines, {100*nopub_val/pt:.0f}% of value")
    groups = {}
    for r in rows:
        groups[r["group"]] = groups.get(r["group"], 0) + int(r["qty"]) * float(r["unit"])
    for g, v in groups.items():
        print(f"  {g:28s} {money(v):>12s}")

def pdf(path=HERE / f"bom{SUFFIX}.pdf"):
    ss = getSampleStyleSheet()
    s = ParagraphStyle("s", parent=ss["BodyText"], fontSize=7.5, leading=9.5)
    b = ParagraphStyle("b", parent=s, fontName="Helvetica-Bold")
    story = [Paragraph("Hangar Scan Challenge: bill of materials" + ("" if VARIANT == "3" else " (2-scanner variant)"), ss["Title"]),
             Paragraph(INTRO +
                       "Every scan is registered to the known hangar walls and floor, so no trackers or fiducials are needed. "
                       "Prices are USD estimates from public sources, not quotes. Integration labour is excluded. "
                       "Notes give the justification for each premium item; assumptions, exclusions and the system write-up follow the table. "
                       f"Date: {datetime.date.today()}.", s),
             Spacer(1, 6),
             Table([["POINT ESTIMATE", "RANGE", "LINE ITEMS", "NO PUBLIC PRICE"],
                    [money(pt), f"{money(lo)} to {money(hi)}", str(len(rows)),
                     f"{len(nopub)} lines, {100*nopub_val/pt:.0f}% of the value"]],
                   style=[("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9)]),
             Spacer(1, 8)]
    data = [[Paragraph(h, b) for h in ["ITEM", "MAKE AND MODEL", "QTY", "UNIT PRICE", "EXTENDED", "BASIS", "SOURCE", "NOTES"]]]
    style = [("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8"))]
    def subtotal(grp):
        gr = [r for r in rows if r["group"] == grp]
        tot = sum(int(r["qty"]) * float(r["unit"]) for r in gr)
        lo_ = sum(int(r["qty"]) * float(r["unit_low"]) for r in gr)
        hi_ = sum(int(r["qty"]) * float(r["unit_high"]) for r in gr)
        data.append([Paragraph(f"Subtotal, {grp.lower()}", b), "", "", "", money(tot), "", "",
                     Paragraph(f"Range {money(lo_)} to {money(hi_)}", s)])
    g = None
    for r in rows:
        if r["group"] != g:
            if g is not None:
                subtotal(g)
            g = r["group"]
            data.append([Paragraph(g, b)] + [""] * 7)
            style += [("SPAN", (0, len(data) - 1), (-1, len(data) - 1)),
                      ("BACKGROUND", (0, len(data) - 1), (-1, len(data) - 1), colors.HexColor("#f4f4f4"))]
        u, l, h, q = float(r["unit"]), float(r["unit_low"]), float(r["unit_high"]), int(r["qty"])
        price = money(u) if l == h else f"{money(u)}<br/>{money(l)} to {money(h)}"
        data.append([Paragraph(r["item"], s), Paragraph(r["make_model"], s), q, Paragraph(price, s),
                     money(q * u), Paragraph(r["basis"], s), Paragraph(r["source"], s), Paragraph(r["notes"], s)])
    subtotal(g)
    data.append([Paragraph("TOTAL", b), "", "", "", money(pt), "", "", Paragraph(f"Range {money(lo)} to {money(hi)}", s)])
    t = Table(data, colWidths=[85, 110, 28, 90, 65, 60, 110, 560], repeatRows=1)
    t.setStyle(TableStyle(style + [("FONTSIZE", (0, 0), (-1, -1), 7.5)]))
    story.append(t)
    for wu in (HERE / "assumptions.md", HERE / f"writeup{SUFFIX}.md"):
        if not wu.exists():
            continue
        story.append(Spacer(1, 12))
        for para in wu.read_text().split("\n\n"):
            if para.lstrip().startswith("- "):                    # markdown bullet list
                items = [l.strip()[2:] for l in para.strip().splitlines()]
                story.append(Paragraph("<br/>".join("&bull; " + i for i in items),
                                       ParagraphStyle("w", parent=s, fontSize=9, leading=12)))
                continue
            if para.lstrip().startswith("|"):                     # markdown table
                lines = [l for l in para.strip().splitlines() if not set(l) <= set("|- ")]
                cells = [[c.strip() for c in l.strip().strip("|").split("|")] for l in lines]
                wt = Table([[Paragraph(c, b if i == 0 else s) for c in r] for i, r in enumerate(cells)],
                           hAlign="LEFT", colWidths=[150] + [95] * (len(cells[0]) - 1))
                wt.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                                        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8"))]))
                story += [wt, Spacer(1, 6)]
                continue
            st = (ss["Heading1"] if para.startswith("# ") else ss["Heading2"]) if para.startswith("#") else ParagraphStyle("w", parent=s, fontSize=9, leading=12)
            story.append(Paragraph(para.lstrip("# ").replace("\n", " "), st))
    SimpleDocTemplate(str(path), pagesize=landscape(A3), leftMargin=24, rightMargin=24,
                      topMargin=24, bottomMargin=24).build(story)
    print("wrote", path)

if __name__ == "__main__":
    summary()
    pdf()

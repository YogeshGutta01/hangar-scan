"""Build bom/bom.pdf from bom/bom.csv in the layout of GMR's sample BOM.
Run: python bom/make_bom.py"""
import csv, pathlib, datetime
from reportlab.lib.pagesizes import landscape, A3
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer

HERE = pathlib.Path(__file__).parent
rows = list(csv.DictReader(open(HERE / "bom.csv")))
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

def pdf(path=HERE / "bom.pdf"):
    ss = getSampleStyleSheet()
    s = ParagraphStyle("s", parent=ss["BodyText"], fontSize=7.5, leading=9.5)
    b = ParagraphStyle("b", parent=s, fontName="Helvetica-Bold")
    story = [Paragraph("Hangar Scan Challenge: bill of materials", ss["Title"]),
             Paragraph("Six overhead Livox lidars find the object. A crane sensor head with a Zivid 2+ L110 scans top surfaces. "
                       "Two MiR600 ground units each carry a lift and a FANUC CRX-20iA/L with a Zivid 2+ M130. Three Leica AT960 "
                       "laser trackers with T-Mac targets give 6-DoF camera poses. Prices are USD estimates from public sources, "
                       f"not quotes. EUR at 1.1127 USD. Integration labour is excluded. Date: {datetime.date.today()}.", s),
             Spacer(1, 6),
             Table([["POINT ESTIMATE", "RANGE", "LINE ITEMS", "NO PUBLIC PRICE"],
                    [money(pt), f"{money(lo)} to {money(hi)}", str(len(rows)),
                     f"{len(nopub)} lines, {100*nopub_val/pt:.0f}% of the value"]],
                   style=[("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 9)]),
             Spacer(1, 8)]
    data = [[Paragraph(h, b) for h in ["ITEM", "MAKE AND MODEL", "QTY", "UNIT PRICE", "EXTENDED", "BASIS", "SOURCE", "NOTES"]]]
    style = [("GRID", (0, 0), (-1, -1), 0.25, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8"))]
    g = None
    for r in rows:
        if r["group"] != g:
            g = r["group"]
            data.append([Paragraph(g, b)] + [""] * 7)
            style += [("SPAN", (0, len(data) - 1), (-1, len(data) - 1)),
                      ("BACKGROUND", (0, len(data) - 1), (-1, len(data) - 1), colors.HexColor("#f4f4f4"))]
        u, l, h, q = float(r["unit"]), float(r["unit_low"]), float(r["unit_high"]), int(r["qty"])
        price = money(u) if l == h else f"{money(u)}<br/>{money(l)} to {money(h)}"
        data.append([Paragraph(r["item"], s), Paragraph(r["make_model"], s), q, Paragraph(price, s),
                     money(q * u), Paragraph(r["basis"], s), Paragraph(r["source"], s), Paragraph(r["notes"], s)])
    data.append([Paragraph("TOTAL", b), "", "", "", money(pt), "", "", Paragraph(f"Range {money(lo)} to {money(hi)}", s)])
    t = Table(data, colWidths=[85, 110, 28, 90, 65, 60, 110, 560], repeatRows=1)
    t.setStyle(TableStyle(style + [("FONTSIZE", (0, 0), (-1, -1), 7.5)]))
    story.append(t)
    wu = HERE / "writeup.md"
    if wu.exists():
        story.append(Spacer(1, 12))
        for para in wu.read_text().split("\n\n"):
            st = ss["Heading2"] if para.startswith("#") else s
            story.append(Paragraph(para.lstrip("# ").replace("\n", " "), st))
    SimpleDocTemplate(str(path), pagesize=landscape(A3), leftMargin=24, rightMargin=24,
                      topMargin=24, bottomMargin=24).build(story)
    print("wrote", path)

if __name__ == "__main__":
    summary()
    pdf()

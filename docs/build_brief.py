"""Typeset the English research brief. Run after the benchmark with reportlab 4.x."""
from pathlib import Path
import json

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
S = json.loads((RES / "summary.json").read_text())
W = S["windows"]
gate = S["gate"]["test"]
strict = json.loads((RES / "source_audit.json").read_text())["strict_test"]
extra = json.loads((RES / "prefix_check.json").read_text())["test"]
assert [W[k]["hits"] for k in ("100", "500", "2000")] == [76, 205, 330]
assert gate["hits"] == 142 and extra["without_prefix"]["hits"] == 197
assert strict["500"]["n"] == 1191
C = canvas.Canvas(str(HERE/"shortlist-audit.pdf"), pagesize=(612, 792), invariant=1)
C.setTitle("When to trust a top-five commit shortlist")
C.setAuthor("Shortlist Audit | Independent study")
ink, sea, muted, rust, pale, rule = "#172D3C", "#006D67", "#496170", "#AE492D", "#E7F3F0", "#C8D6D9"
H, B, T, I, M = "Helvetica", "Helvetica-Bold", "Times-Bold", "Times-Italic", "Courier"
X, R = 44, 568


def fill(col):
    C.setFillColor(colors.HexColor(col))


def text(x, y, s, size=10, font=H, col=ink, align="left"):
    fill(col)
    C.setFont(font, size)
    f = {"left": C.drawString, "right": C.drawRightString, "center": C.drawCentredString}[align]
    f(x, 792-y, s)


def line(x, y, xx, yy, col=rule, wt=.6):
    C.setLineWidth(wt)
    C.setStrokeColor(colors.HexColor(col))
    C.line(x, 792-y, xx, 792-yy)


def box(x, y, w, h, col):
    fill(col)
    C.rect(x, 792-y-h, w, h, fill=1, stroke=0)


def para(x, y, width, body, size=10.5, lead=14.5, col=ink, maxh=None):
    obj = Paragraph(body, ParagraphStyle("p", fontName=H, fontSize=size, leading=lead,
                                         textColor=colors.HexColor(col), splitLongWords=False))
    _, height = obj.wrap(width, 750)
    if maxh and height > maxh+.1:
        raise ValueError((height, body))
    obj.drawOn(C, x, 792-y-height)
    return y+height


def link(x, y, s, url, size=8.6, font=H):
    text(x, y, s, size, font, sea)
    w = C.stringWidth(s, font, size)
    line(x, y+1.6, x+w, y+1.6, sea, .4)
    C.linkURL(url, (x, 790-y, x+w, 793-y+size), relative=0, thickness=0)


def frame(n, right):
    text(X, 33, "SHORTLIST AUDIT", 9, B, sea)
    text(R, 33, right, 8.5, B, muted, "right")
    line(X, 43, R, 43, ink, .9)
    line(X, 749, R, 749)
    text(X, 766, "Independent study   /   Public Linux graphics history   /   December 2026", 8.3, H, muted)
    text(R, 766, f"{n}   /   2", 8.8, B, ink, "right")


def section(y, label):
    text(X, y, label, 16, T)


def table(y, titles, rows, xs):
    for j, (v, x) in enumerate(zip(titles, xs)):
        text(x, y, v, 8.7, B, muted, "right" if j else "left")
    line(X, y+6, R, y+6)
    for i, row in enumerate(rows):
        yy = y+23+21*i
        highlight = i == 1
        if highlight:
            box(X, yy-14, R-X, 20, pale)
        for j, (v, x) in enumerate(zip(row, xs)):
            text(x, yy, v, 10.2, B if highlight else H, sea if highlight else ink, "right" if j else "left")
    line(X, yy+7, R, yy+7)


frame(1, "01    /    RETRIEVAL AND RANKING")
text(X, 82, "When to trust a top-five commit shortlist", 26.3, T)
text(X, 101, "An independent project inspired by my Intel internship and UC Berkeley's public CS 189/289A lectures.", 10, H, sea)
para(X, 111, 524, "Searching 2,000 earlier commits instead of 500 recovered <b>125 more references</b> across 1,256 Linux graphics fixes, with the same ranker and five review slots.", 11.6, 14.5, ink, 30)
section(161, "What did the model have a chance to find?")
para(X, 172, 524, "For each fix, the model used its title to rank earlier changes in the Linux Direct Rendering Manager (DRM) history. A hit means the first five included the change linked by the developer. Every fix counts, including those whose linked change fell outside the search window.", 10.4, 14.2, ink, 43)
text(X, 239, "OUTCOMES PER 1,256 FIXES", 8.7, B, muted)
for xx, color, title in [(245, sea, "Top-five hit"), (330, "#DD9A60", "Ranked below five"), (447, "#DCE5E8", "Outside window")]:
    box(xx, 231.5, 9, 9, color)
    text(xx+14, 239, title, 8.5, H, ink)
for i, label in enumerate(("100", "500", "2000")):
    d = W[label]
    y = 254+i*34
    text(X, y+14, f"{int(label):,}", 10.2, B)
    xx = 92
    for j, (value, color) in enumerate(zip([d["hits"], d["in_pool"]-d["hits"], d["n"]-d["in_pool"]], [sea, "#DD9A60", "#DCE5E8"])):
        width = (R-xx if j == 2 else (R-92)*value/d["n"])
        box(xx, y, width, 21, color)
        if width > 24:
            text(xx+width/2, y+14, f"{value:,}", 9.3, B, "#FFFFFF" if j == 0 else ink, "center")
        xx += width
text(92, 358, "The 100-change window also had 21 in-pool misses, shown in amber.", 8.7, H, muted)
table(383, ["Search depth", "Target in pool", "Hit@5 if in pool", "All-case Hit@5", "Hits"], [
    (f"{int(k):,} commits", f"{d['pool_recall']:.1%}", f"{d['conditional_hit5']:.1%}", f"{d['hit5']:.1%}", str(d["hits"])) for k,d in W.items()
], [50, 237, 365, 490, 560])
para(X, 486, 524, "<b>Two denominators give different answers.</b> At depth 500 the ranker hit 205 of 326 reachable targets (62.9%). Across all 1,256 fixes it hit 16.3%. Expanding to 2,000 gained 143 hits and lost 18, a net gain of 10.0 percentage points (95% paired month bootstrap interval, +8.1 to +11.9).", 10.4, 14.1, ink, 44)
section(559, "How much did learning add?")
para(X, 571, 524, "At depth 500, the five newest changes found 13 targets. Title TF-IDF cosine found 191. A conditional logit model combining title, path, subsystem and recency features found 205. Its 1.1-point gain over TF-IDF had a 95% interval of 0.0 to 2.3 points. The evidence for widening the search was stronger.", 10.4, 14.1, ink, 56.6)
box(X, 633, 524, 65, pale)
para(56, 644, 499, "<b>What this measures.</b> The fix title is a retrospective proxy for a symptom. Earlier commit times can span different branches. These windows approximate a search budget. They do not reconstruct a known passing and failing build or establish which change caused a bug.", 10, 13.7, ink, 42)
para(X, 712, 524, "Data from M. Maes Bermejo, J. M. Gonzalez-Barahona, M. Gallego and G. Robles, <i>A dataset of Linux Kernel commits</i> (2024). DRM subset and derived metrics. CC BY 4.0.", 8.4, 11, muted, 22)
link(410, 732, "doi.org/10.5281/zenodo.10654193", "https://doi.org/10.5281/zenodo.10654193", 8.5)
C.showPage()

frame(2, "02    /    CONFIDENCE AND ERRORS")
text(X, 82, "Which shortlists deserve a closer look?", 25.6, T)
para(X, 96, 524, "A logistic model estimated whether the list would contain the linked change, including cases where the search missed it entirely. Its cutoff of 0.279 was set to show about one quarter of the 2021 validation lists. The test used the same cutoff and a 500-change window.", 10.6, 14.6, ink, 44)
table(165, ["Policy", "Lists shown", "Coverage", "Hits / shown", "Hits retained"], [
    ["Show every list", "1,256", "100.0%", "16.3%", "205 / 205"],
    ["Apply the cutoff", "357", "28.4%", "39.8%", "142 / 205"]
], [50, 264, 357, 458, 559])
para(X, 235, 524, "The cutoff withheld 899 lists, including 63 that would have succeeded. Of the 357 lists shown, 215 still missed. Mean predicted success was 22.0% across all cases, above the observed 16.3%. The score helps prioritize review but overstates the chance of success.", 10.3, 14.1, ink, 43)
section(307, "Two errors call for different fixes")
for x, header, sha, body in [
    (44, "A confident miss", "025654ae429112aabf6875870c06d6a7ee475104",
     "The model gave an AMD graphics fix a 74.5% chance of a hit. The linked change was 581 commits back, beyond the 500 candidates. At depth 2,000 it ranked third. Reordering the first 500 could never have recovered it."),
    (319, "A misleading subsystem match", "751a9d69b19702af35b0fedfb8ff362027c1cf0c",
     "An i915 fix pointed to a shared stack-depot change. TF-IDF ranked it third. The model put it 64th, behind changes with matching prefixes. Setting the prefix weight to zero moved it to second without retraining."),
]:
    text(x, 332, header, 11.5, B, sea)
    link(x, 349, sha[:12], "https://github.com/torvalds/linux/commit/"+sha, 9.2, M)
    para(x, 359, 246, body, 10.1, 13.7, ink, 85)
line(306, 320, 306, 444)
box(X, 457, 524, 51, pale)
para(56, 467, 499, "<b>Would removing the prefix feature help overall?</b> In a follow-up check inspired by the i915 error, it rescued 8 cases and lost 16, leaving 197 hits. This exploratory result gives little reason to remove the feature globally.", 9.9, 13.2, ink, 40)
section(537, "How the replay was checked")
para(X, 549, 524, "<b>Chronology.</b> The data contain 93,088 single-parent DRM changes. Filtering and deduplication left 4,289 fixes. Of 1,823 training fixes from 2015-19, 619 had reachable targets at depth 500. The hit model used 587 fixes from 2020, the cutoff used 623 from 2021 and testing used 1,256 from 2022-23.", 10.1, 13.8, ink, 55.3)
para(X, 606, 524, "<b>Source check.</b> All 1,256 test labels matched a developer Fixes reference. Requiring one parsed reference, a target in the corpus and distinct titles left 1,191 cases. Hit@5 rose from 16.7% at depth 500 to 27.0% at 2,000. The original comparison used 4,000 paired resamples of 23 calendar months.", 10.1, 13.8, ink, 55.3)
para(X, 663, 524, "<b>Next test.</b> Use issue text recorded before diagnosis and an ancestry-verified build range. Measure review time directly before drawing conclusions about engineer productivity.", 10.1, 13.8, ink, 42)
link(X, 721, "CS 189/289A, Spring 2025", "https://people.eecs.berkeley.edu/~jrs/189/", 8.8, B)
text(164, 721, "Public lectures on validation, decision risk, logistic regression and regularization.", 8.65, H, muted)
text(X, 736, "AI-assisted implementation and analysis. The benchmark uses only public Linux records.", 8.6, H, muted)
C.showPage()
C.save()

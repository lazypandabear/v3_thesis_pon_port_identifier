#!/usr/bin/env python3
"""Generate the fillable Task-Technology Fit (TTF) survey form PDF for the
thesis NAP/PON port audit application.

Improvements over the first-draft form:
- SAT2 rewritten as a true satisfaction item (the old wording, "should be
  further developed", was double-edged and could not be averaged with SAT1).
- Items reference what testers actually experience in the app (24-port
  geometry overlay, status labels, NIMS record comparison, guided capture).
- New TEC5 response-time/reliability item (standard TTF sub-dimension).
- The 1-5 scale legend repeats at every section so respondents never lose
  track of the columns; radio targets enlarged for phone/tablet PDF viewers.
- Construct codes (TC1...) kept for analysis but rendered small and muted.

Output: docs/TTF_Survey_Form_NAP_Port_Audit_App_v2.pdf (interactive AcroForm:
radio groups, checkboxes, single-line and multiline text fields).
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen import canvas

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "docs" / "TTF_Survey_Form_NAP_Port_Audit_App_v2.pdf"

PAGE_W, PAGE_H = A4
MARGIN = 46
CONTENT_W = PAGE_W - 2 * MARGIN

INK = HexColor("#1a1a1a")
MUTED = HexColor("#6b6a66")
BRAND = HexColor("#1f4e79")
SECTION_BG = HexColor("#e8f0f8")
FIELD_BORDER = HexColor("#9aa5b1")
FIELD_BG = HexColor("#fbfcfe")
CONSENT_BG = HexColor("#fdf6e3")

RADIO_SIZE = 13
LIKERT_XS = [PAGE_W - MARGIN - 5 * 34 + i * 34 + 10 for i in range(5)]
ITEM_TEXT_W = LIKERT_XS[0] - MARGIN - 44

LIKERT_LEGEND = "1 = Strongly disagree   2 = Disagree   3 = Neutral   4 = Agree   5 = Strongly agree"

SECTIONS = [
    (
        "Section 1 - About the audit task itself",
        "These first questions are about the NAP port audit TASK, not the app.",
        [
            ("TC1", "Auditing a NAP requires accurately identifying the position of each individual port (all 24 ports)."),
            ("TC2", "Auditing a NAP requires reliably determining each port's status: occupied, vacant with dust cap, or vacant without dust cap."),
            ("TC3", "The task requires clear photo evidence that can support audit or QA decisions."),
            ("TC4", "Checking ports manually one by one is repetitive and time-consuming."),
        ],
    ),
    (
        "Section 2 - About the application's capabilities",
        "Rate the app based on what you saw while using it with the test images.",
        [
            ("TEC1", "The app clearly marks where each port is located on the NAP photo (colored overlay on all 24 ports)."),
            ("TEC2", "The status labels shown per port (occupied / vacant with dust cap / vacant without dust cap) are useful for audit review."),
            ("TEC3", "The results (overlay image, port status list, confidence values) are presented in a way that is easy to understand."),
            ("TEC4", "The comparison between the app's result and the NIMS/inventory record for each port is relevant to real audit work."),
            ("TEC5", "The app returns its results within an acceptable time for field use."),
        ],
    ),
    (
        "Section 3 - How well the app fits the task",
        "",
        [
            ("FIT1", "The app's capabilities match what the NAP port audit task requires."),
            ("FIT2", "The app supports the way I would naturally inspect and verify port status."),
            ("FIT3", "The app's output is suitable for comparing the physical port condition against inventory or audit records."),
            ("FIT4", "The app handled the NAP layouts and photo conditions in the test images appropriately."),
        ],
    ),
    (
        "Section 4 - Expected impact on audit work",
        "",
        [
            ("PI1", "Using the app can reduce the time needed to audit NAP ports compared with fully manual checking."),
            ("PI2", "Using the app can make port status identification more consistent between audits and between auditors."),
            ("PI3", "Using the app can help reduce missed or overlooked ports during an audit."),
            ("PI4", "Using the app can support more accurate audit documentation and decision-making."),
        ],
    ),
    (
        "Section 5 - Willingness to use",
        "",
        [
            ("U1", "I would use this app as an assistive tool for NAP port audits if it were available in my work setting."),
            ("U2", "The app is useful as a human-in-the-loop tool, where I can still verify and correct its output."),
        ],
    ),
    (
        "Section 6 - Overall assessment",
        "",
        [
            ("SAT1", "Overall, the app is suitable for supporting the NAP port audit task."),
            ("SAT2", "Overall, I am satisfied with how the app performed in the audit scenarios I tested."),
        ],
    ),
]

OPEN_QUESTIONS = [
    ("q_most_helpful", "1. Which part of the application was MOST helpful to you? Why?"),
    ("q_difficulties", "2. What difficulties, errors, or wrong results did you notice while using the application?"),
    ("q_improvements", "3. What improvements would you recommend before this app is used in real audit work?"),
]


class FormBuilder:
    def __init__(self, path: Path):
        self.c = canvas.Canvas(str(path), pagesize=A4)
        self.form = self.c.acroForm
        self.page_num = 0
        self.y = 0.0
        self._start_page()

    # ---------- page chrome ----------
    def _start_page(self):
        self.page_num += 1
        c = self.c
        c.setFillColor(BRAND)
        c.rect(0, PAGE_H - 40, PAGE_W, 40, stroke=0, fill=1)
        c.setFillColor(white)
        c.setFont("Helvetica-Bold", 12.5)
        c.drawString(MARGIN, PAGE_H - 26, "Task-Technology Fit (TTF) Survey - NAP/PON Port Audit Application")
        c.setFillColor(MUTED)
        c.setFont("Helvetica", 8)
        c.drawCentredString(PAGE_W / 2, 24, f"Computer Vision-Based PON/NAP Port Audit Application - TTF Evaluation Instrument - Page {self.page_num}")
        self.y = PAGE_H - 64

    def _new_page(self):
        self.c.showPage()
        self._start_page()

    def ensure(self, needed: float):
        if self.y - needed < 44:
            self._new_page()

    # ---------- text helpers ----------
    def para(self, text: str, size=9.5, color=INK, bold=False, leading=None, width=CONTENT_W, x=MARGIN, gap=6):
        font = "Helvetica-Bold" if bold else "Helvetica"
        leading = leading or size + 3
        lines = simpleSplit(text, font, size, width)
        self.ensure(len(lines) * leading + gap)
        self.c.setFont(font, size)
        self.c.setFillColor(color)
        for line in lines:
            self.c.drawString(x, self.y, line)
            self.y -= leading
        self.y -= gap

    def section_bar(self, title: str):
        self.ensure(30)
        self.c.setFillColor(SECTION_BG)
        self.c.rect(MARGIN - 6, self.y - 6, CONTENT_W + 12, 20, stroke=0, fill=1)
        self.c.setFillColor(BRAND)
        self.c.setFont("Helvetica-Bold", 10.5)
        self.c.drawString(MARGIN, self.y, title)
        self.y -= 24

    # ---------- form widgets ----------
    def text_field(self, name: str, label: str, x: float, w: float, label_w: float | None = None):
        self.c.setFont("Helvetica", 9.5)
        self.c.setFillColor(INK)
        self.c.drawString(x, self.y, label)
        lw = label_w if label_w is not None else self.c.stringWidth(label, "Helvetica", 9.5) + 8
        self.form.textfield(
            name=name, tooltip=label,
            x=x + lw, y=self.y - 5, width=w - lw, height=17,
            borderColor=FIELD_BORDER, fillColor=FIELD_BG, textColor=INK,
            borderWidth=0.75, fontSize=9.5, forceBorder=True,
        )

    def checkbox(self, name: str, label: str, x: float, size=13, tooltip=None):
        self.form.checkbox(
            name=name, tooltip=tooltip or label,
            x=x, y=self.y - 3, size=size,
            buttonStyle="check", borderColor=FIELD_BORDER, fillColor=FIELD_BG,
            textColor=INK, borderWidth=1, forceBorder=True,
        )
        self.c.setFont("Helvetica", 9.5)
        self.c.setFillColor(INK)
        self.c.drawString(x + size + 6, self.y, label)

    def radio_row(self, group: str, options: list[tuple[str, str]], x: float, gap_extra=26, size=12):
        """options: list of (export_value, label)."""
        cx = x
        self.c.setFont("Helvetica", 9.5)
        for value, label in options:
            self.form.radio(
                name=group, tooltip=f"{group}: {label}", value=value,
                x=cx, y=self.y - 3, size=size,
                buttonStyle="circle", shape="circle",
                borderColor=FIELD_BORDER, fillColor=FIELD_BG, textColor=INK,
                borderWidth=1, forceBorder=True, selected=False,
            )
            self.c.setFillColor(INK)
            self.c.drawString(cx + size + 5, self.y, label)
            cx += size + 5 + self.c.stringWidth(label, "Helvetica", 9.5) + gap_extra

    def multiline(self, name: str, height: float, tooltip: str):
        self.ensure(height + 8)
        self.form.textfield(
            name=name, tooltip=tooltip,
            x=MARGIN, y=self.y - height + 10, width=CONTENT_W, height=height,
            borderColor=FIELD_BORDER, fillColor=FIELD_BG, textColor=INK,
            borderWidth=0.75, fontSize=9.5, forceBorder=True,
            fieldFlags="multiline",
        )
        self.y -= height + 2

    # ---------- likert ----------
    def likert_header(self):
        self.ensure(30)
        self.c.setFont("Helvetica", 8)
        self.c.setFillColor(MUTED)
        self.c.drawString(MARGIN, self.y, LIKERT_LEGEND)
        self.c.setFont("Helvetica-Bold", 9.5)
        self.c.setFillColor(BRAND)
        for i, x in enumerate(LIKERT_XS, start=1):
            self.c.drawCentredString(x + RADIO_SIZE / 2, self.y, str(i))
        self.y -= 17

    def likert_item(self, code: str, text: str):
        lines = simpleSplit(text, "Helvetica", 9.5, ITEM_TEXT_W)
        row_h = max(RADIO_SIZE + 9, len(lines) * 12 + 8)
        if self.y - row_h < 44:
            self._new_page()
            self.likert_header()
        ty = self.y
        self.c.setFont("Helvetica-Bold", 7)
        self.c.setFillColor(MUTED)
        self.c.drawString(MARGIN, ty, code)
        self.c.setFont("Helvetica", 9.5)
        self.c.setFillColor(INK)
        for line in lines:
            self.c.drawString(MARGIN + 26, ty, line)
            ty -= 12
        mid_y = self.y - (len(lines) - 1) * 12 / 2
        for i, x in enumerate(LIKERT_XS, start=1):
            self.form.radio(
                name=f"scale_{code}", tooltip=f"{code} - rating {i}", value=str(i),
                x=x, y=mid_y - RADIO_SIZE / 2 - 1, size=RADIO_SIZE,
                buttonStyle="circle", shape="circle",
                borderColor=FIELD_BORDER, fillColor=FIELD_BG, textColor=INK,
                borderWidth=1, forceBorder=True, selected=False,
            )
        self.y -= row_h
        self.c.setStrokeColor(HexColor("#e3e1da"))
        self.c.setLineWidth(0.5)
        self.c.line(MARGIN, self.y + 5, PAGE_W - MARGIN, self.y + 5)

    def save(self):
        self.c.save()


def main() -> None:
    b = FormBuilder(OUT_PATH)

    # ---------------- Page 1 ----------------
    b.para("Evaluation of the Computer Vision-Based PON/NAP Port Audit Application", size=13, bold=True, color=BRAND, gap=10)

    b.section_bar("A. Purpose and What You Will Evaluate")
    b.para("Purpose: This survey evaluates how well the mobile NAP/PON port audit application fits the real task of "
           "inspecting NAP ports and validating audit records. Your answers support an academic study using the "
           "Task-Technology Fit (TTF) framework.", color=MUTED)
    b.para("What the application does: From a phone photo of a NAP box, the app automatically locates all 24 ports "
           "(shown as a colored overlay), labels each port as occupied, vacant with dust cap, or vacant without dust "
           "cap, and compares each result against the NIMS/inventory record to flag mismatches. It also guides photo "
           "capture and can recommend a free port during provisioning.", color=MUTED)
    b.para("How to answer: Use the app with the provided test images first. Then, for every statement in Section C, "
           "tap ONE circle from 1 (Strongly disagree) to 5 (Strongly agree). Tapping a different circle in the same "
           "row changes your answer. Checkboxes allow multiple selections. Text boxes can be typed into directly.",
           color=MUTED)

    b.section_bar("B. Respondent Information (minimal)")
    b.text_field("respondent_name_or_code", "Name / Code (optional):", MARGIN, CONTENT_W * 0.55)
    b.text_field("date", "Date:", MARGIN + CONTENT_W * 0.58, CONTENT_W * 0.42)
    b.y -= 24
    b.text_field("position_title", "Position / Title:", MARGIN, CONTENT_W * 0.55)
    b.text_field("department_unit", "Department / Unit:", MARGIN + CONTENT_W * 0.58, CONTENT_W * 0.42)
    b.y -= 26

    b.para("Role related to NAP/PON audit or network operations (check all that apply):", bold=True, gap=8)
    col_w = CONTENT_W / 3
    roles_rows = [
        [("role_field_technician", "Field technician"), ("role_network_operations", "Network operations"), ("role_qa_audit", "QA / audit")],
        [("role_engineer", "Engineer / planner"), ("role_supervisor_manager", "Supervisor / manager"), ("role_other", "Other:")],
    ]
    for row in roles_rows:
        b.ensure(22)
        for i, (name, label) in enumerate(row):
            b.checkbox(name, label, MARGIN + i * col_w)
        b.y -= 22
    b.form.textfield(name="role_other_text", tooltip="Other role", x=MARGIN + 2 * col_w + 52, y=b.y + 17,
                     width=col_w - 60, height=16, borderColor=FIELD_BORDER, fillColor=FIELD_BG,
                     textColor=INK, borderWidth=0.75, fontSize=9.5, forceBorder=True)
    b.y -= 4

    b.para("Years of related experience:", bold=True, gap=8)
    b.ensure(24)
    b.radio_row("years_experience", [("lt1", "Less than 1"), ("1to3", "1-3"), ("4to6", "4-6"), ("7plus", "7 or more")], MARGIN + 8)
    b.y -= 26

    b.para("How familiar are you with NAP/PON port inspection?", bold=True, gap=8)
    b.ensure(24)
    b.radio_row("familiarity", [("low", "Low"), ("moderate", "Moderate"), ("high", "High")], MARGIN + 8)
    b.y -= 30

    b.ensure(52)
    b.c.setFillColor(CONSENT_BG)
    b.c.rect(MARGIN - 6, b.y - 34, CONTENT_W + 12, 48, stroke=0, fill=1)
    b.checkbox("consent", "", MARGIN + 2, tooltip="Consent to use responses for academic research")
    consent_text = ("I confirm that I have used or reviewed the application with the provided test images, and I agree "
                    "that my responses may be used for academic research and system evaluation. No sensitive personal "
                    "information is required in this form.")
    lines = simpleSplit(consent_text, "Helvetica", 8.8, CONTENT_W - 34)
    b.c.setFont("Helvetica", 8.8)
    b.c.setFillColor(INK)
    ty = b.y + 4
    for line in lines:
        b.c.drawString(MARGIN + 24, ty, line)
        ty -= 11
    b.y = ty - 12

    # ---------------- Section C (pages 2-3) ----------------
    b._new_page()
    b.section_bar("C. Task-Technology Fit Evaluation")
    b.para("For each statement, tap one circle: 1 = Strongly disagree, 2 = Disagree, 3 = Neutral, 4 = Agree, "
           "5 = Strongly agree.", color=MUTED, gap=10)

    for title, subtitle, items in SECTIONS:
        b.ensure(70)
        b.section_bar(title)
        if subtitle:
            b.para(subtitle, size=8.8, color=MUTED, gap=4)
        b.likert_header()
        for code, text in items:
            b.likert_item(code, text)
        b.y -= 8

    # ---------------- Section D ----------------
    b.ensure(120)
    b.section_bar("D. Your Comments")
    for name, label in OPEN_QUESTIONS:
        b.para(label, bold=True, gap=4)
        b.multiline(name, 58, label)
        b.y -= 10

    b.ensure(50)
    b.para("Would you recommend this application for further pilot testing?", bold=True, gap=8)
    b.radio_row("recommend_pilot", [("yes", "Yes"), ("maybe", "Maybe"), ("no", "No")], MARGIN + 8)
    b.y -= 26
    b.para("If No or Maybe, please briefly explain:", bold=True, gap=4)
    b.multiline("q_recommend_explain", 44, "Explanation for No/Maybe")
    b.y -= 12

    b.ensure(70)
    b.c.setFillColor(HexColor("#e7efe2"))
    b.c.rect(MARGIN - 6, b.y - 48, CONTENT_W + 12, 62, stroke=0, fill=1)
    b.c.setFont("Helvetica-Bold", 9)
    b.c.setFillColor(HexColor("#3c5a32"))
    b.c.drawString(MARGIN, b.y, "Researcher Note")
    note = ("This survey follows the Task-Technology Fit (TTF) framework. Item groups: Task Characteristics (TC1-TC4), "
            "Technology Characteristics (TEC1-TEC5), Task-Technology Fit (FIT1-FIT4), Performance Impact (PI1-PI4), "
            "Utilization/Assistive Use (U1-U2), Overall Suitability/Satisfaction (SAT1-SAT2). Analyze with frequency, "
            "percentage, weighted mean, and verbal interpretation as applicable.")
    lines = simpleSplit(note, "Helvetica", 8.2, CONTENT_W - 8)
    b.c.setFont("Helvetica", 8.2)
    ty = b.y - 12
    for line in lines:
        b.c.drawString(MARGIN, ty, line)
        ty -= 10

    b.save()
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

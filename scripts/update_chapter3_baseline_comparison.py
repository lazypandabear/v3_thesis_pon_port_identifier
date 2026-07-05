from pathlib import Path
from docx import Document
from docx.shared import Pt, Inches
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT

BASE = Path('/home/lazypandabear/vscode/v2_thesis_pon_port_identifier')
SRC = BASE / 'deliverables/chapter3_methodology_geometry_aware_pon_UPDATED.docx'
OUT = BASE / 'deliverables/chapter3_methodology_geometry_aware_pon_UPDATED_with_baseline_comparison.docx'

doc = Document(SRC)

def format_run(run, bold=False, size=11):
    run.font.name = 'Arial'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    run.font.size = Pt(size)
    run.bold = bold


def set_body_para(p, text):
    p.text = ''
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5)
    p.paragraph_format.line_spacing = 2
    r = p.add_run(text)
    format_run(r)


def set_lead_para(p, lead, body):
    p.text = ''
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5)
    p.paragraph_format.line_spacing = 2
    r1 = p.add_run(lead + '. ')
    format_run(r1, bold=True)
    r2 = p.add_run(body)
    format_run(r2)


def insert_after(paragraph, lead=None, body=None, text=None):
    new_p = OxmlElement('w:p')
    paragraph._p.addnext(new_p)
    p = paragraph._parent.add_paragraph()
    p._p = new_p
    if lead is not None:
        set_lead_para(p, lead, body or '')
    else:
        set_body_para(p, text or '')
    return p


def find_para_start(prefix):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise RuntimeError(f'Paragraph not found: {prefix}')

# 1) Research Design: add concise baseline rationale after Experimental Design.
exp = find_para_start('Experimental Design.')
insert_after(
    exp,
    lead='Baseline Comparison Design',
    body=('A traditional direct detection method was included as a baseline comparison for the experimental component. '
          'The baseline method directly detects candidate port-like regions from the full NAP image and does not use four-point localization, homography, fixed 24-port inference, or predefined port-grid priors. '
          'This comparison was conducted to determine whether direct detection alone is sufficient for structured NAP audit processing and to evaluate the extent to which the proposed geometry-aware method improves complete and ordered 24-port output generation.')
)

# 2) Data Generation Procedure: insert baseline phase before survey and renumber survey phase.
survey = find_para_start('Phase 9: Survey Administration.')
set_lead_para(
    survey,
    'Phase 10: Survey Administration',
    'After the developed application was introduced, demonstrated, or evaluated by the respondents, the TAM-based questionnaire was administered to nine respondents from the Plant Records Engineering and Inventory Audit Team from June 15 to 19, 2026. The collected responses were encoded and summarized for descriptive statistical analysis using weighted mean and verbal interpretation.'
)
phase8 = find_para_start('Phase 8: Inventory Matching and Audit Report Generation.')
insert_after(
    phase8,
    lead='Phase 9: Baseline Comparison with Traditional Direct Detection Method',
    body=('The same validation images were processed using a traditional direct detection baseline and the proposed geometry-aware pipeline. '
          'The traditional baseline generated candidate port detections directly from the full NAP image, while the geometry-aware method generated the expected ordered 24-port array from localized reference points and NAP geometric priors. '
          'The resulting outputs were compared in terms of localization or bounding-box metrics, number of detected or generated ports, exact 24-port image completeness, prediction consistency, processing time, and suitability for producing structured port-level audit records.')
)

# 3) Data Case Analysis: add baseline analysis paragraph after RQ2.
rq2 = find_para_start('Analysis for Research Question 2.')
insert_after(
    rq2,
    lead='Analysis of Baseline Comparison',
    body=('The outputs of the traditional direct detection baseline and the proposed geometry-aware method were compared using descriptive performance metrics. '
          'The comparison included precision, recall, F1-score, mean matched intersection over union where applicable, processing time per image, frames per second, number of predicted or generated ports, and exact 24-port image completeness rate. '
          'The interpretation emphasized not only bounding-box overlap but also the ability of each method to generate the complete and ordered port-level output required for NAP audit processing.')
)

# 4) Metrics table: add baseline comparison row after RQ2 if absent.
metrics = doc.tables[0]
if not any('Baseline comparison' in cell.text for row in metrics.rows for cell in row.cells):
    row = metrics.add_row()
    vals = [
        'Baseline comparison',
        'Precision, recall, F1-score, mean matched IoU, processing time, FPS, and exact 24-port completeness',
        'Compares the traditional direct detection output against the proposed geometry-aware output for structured NAP audit suitability.'
    ]
    for cell, val in zip(row.cells, vals):
        cell.text = ''
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        p = cell.paragraphs[0]
        r = p.add_run(val)
        format_run(r, size=10)

# 5) Remove obsolete survey-to-encode item from final checklist because survey has already been conducted and analyzed for Chapter 4.
for p in doc.paragraphs:
    t = p.text.strip()
    if t.startswith('• Encode the actual survey results'):
        p.text = ''
        r = p.add_run('• Final survey-result values in Chapter 4 should be cross-checked against the encoded TAM spreadsheet before final binding.')
        format_run(r)

# 6) Ensure all runs keep Arial 11 unless table cells are already size 10.
for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        if run.font.size is None:
            format_run(run, bool(run.bold))
        else:
            run.font.name = 'Arial'
            run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')

doc.save(OUT)
print(f'saved={OUT}')

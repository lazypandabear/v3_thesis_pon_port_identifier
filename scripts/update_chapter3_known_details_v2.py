from docx import Document
from docx.shared import Pt, Inches
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path

DOCX = Path('deliverables/chapter3_methodology_geometry_aware_pon_UPDATED.docx')
OUT = DOCX

doc = Document(DOCX)

def format_run(run, bold=False):
    run.font.name = 'Arial'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    run.font.size = Pt(11)
    run.bold = bold

def set_bold_lead_para(p, lead, body):
    p.text = ''
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5)
    p.paragraph_format.line_spacing = 2
    r1 = p.add_run(lead + '. ')
    format_run(r1, True)
    r2 = p.add_run(body)
    format_run(r2, False)

updates = {
    'Descriptive Survey Design': 'The descriptive survey design was used to assess the degree of acceptance of the developed application by the intended users. A structured TAM-based questionnaire was administered to nine respondents from the Plant Records Engineering and Inventory Audit Team from June 15 to 19, 2026, after the respondents were introduced to, allowed to evaluate, or shown the workflow of the developed application. The survey measured perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. Responses were collected using a five-point Likert scale and analyzed using descriptive statistics, particularly weighted mean and verbal interpretation, to determine the overall degree of acceptance of the developed application.',
    'Survey Responses': 'Survey responses were collected from nine respondents who were part of the Plant Records Engineering and Inventory Audit Team. The respondents were selected through purposive sampling because they had relevant familiarity with NAP port records, field operations, and network inventory validation. The survey was administered from June 15 to 19, 2026.',
    'Technology Acceptance Model Questionnaire': 'For the descriptive survey component, a structured questionnaire based on the Technology Acceptance Model was used to evaluate user acceptance of the developed application. The questionnaire measured four constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. The instrument used a five-point Likert scale, where 5 indicates Very Satisfactory, 4 indicates Satisfactory, 3 indicates Neutral, 2 indicates Poor, and 1 indicates Very Poor. The questionnaire is included as Appendix 1: Technology Acceptance Model Questionnaire.',
    'Phase 9: Survey Administration': 'After the developed application was introduced, demonstrated, or evaluated by the respondents, the TAM-based questionnaire was administered to nine respondents from the Plant Records Engineering and Inventory Audit Team from June 15 to 19, 2026. The collected responses were encoded and summarized for descriptive statistical analysis using weighted mean and verbal interpretation.',
}

changed = 0
for p in doc.paragraphs:
    stripped = p.text.strip()
    for lead, body in updates.items():
        if stripped.startswith(lead + '.'):
            set_bold_lead_para(p, lead, body)
            changed += 1

# Ensure final checklist has exactly the current remaining items, avoiding stale blanks.
start_idx = None
for i, p in enumerate(doc.paragraphs):
    if p.text.strip() == 'Items to Finalize Before Submission':
        start_idx = i
        break
if start_idx is not None:
    remaining = [
        '• Final system architecture figure number and caption will be edited manually by the researcher once the figure is inserted in the manuscript.',
        '• Encode the actual survey results and compute the weighted mean per item, per construct, and overall degree of acceptance for Chapter 4 reporting.'
    ]
    for idx, text in enumerate(remaining):
        p = doc.paragraphs[start_idx+1+idx]
        p.text = ''
        r = p.add_run(text)
        format_run(r)
    # clear all following paragraphs created by old checklist if any
    for p in doc.paragraphs[start_idx+1+len(remaining):]:
        if p.text.strip().startswith('• '):
            p.text = ''

for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        format_run(run, bool(run.bold))

doc.save(OUT)
print(f'saved={OUT.resolve()}')
print(f'changed={changed}')

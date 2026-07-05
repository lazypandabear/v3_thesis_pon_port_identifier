from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn
from pathlib import Path

DOCX = Path('deliverables/chapter3_methodology_geometry_aware_pon.docx')
OUT = Path('deliverables/chapter3_methodology_geometry_aware_pon_UPDATED.docx')

if not DOCX.exists():
    raise FileNotFoundError(DOCX)

doc = Document(DOCX)

replacements = {
    'Survey responses were collected from the intended users of the developed application. The respondents were selected through purposive sampling because they were expected to have relevant familiarity with NAP port records, field operations, or network inventory validation. The final manuscript should specify the actual number of respondents, respondent groupings, and date or period of survey administration.':
    'Survey responses were collected from nine respondents who were part of the Plant Records Engineering and Inventory Audit Team. The respondents were selected through purposive sampling because they had relevant familiarity with NAP port records, field operations, and network inventory validation. The survey was administered from June 15 to 19, 2026.',

    'After the developed application was introduced, demonstrated, or evaluated by the respondents, the TAM-based questionnaire was administered. The collected responses were encoded and summarized for descriptive statistical analysis. The final manuscript should include the actual respondent count, respondent profile, survey administration procedure, and encoded results.':
    'After the developed application was introduced, demonstrated, or evaluated by the respondents, the TAM-based questionnaire was administered to nine respondents from the Plant Records Engineering and Inventory Audit Team from June 15 to 19, 2026. The collected responses were encoded and summarized for descriptive statistical analysis using weighted mean and verbal interpretation.',

    'For the TAM survey, the following verbal interpretation scale may be used, subject to adviser approval and alignment with the final survey instrument.':
    'For the TAM survey, the following verbal interpretation scale was used to interpret the weighted mean results of each item, construct, and the overall degree of acceptance.',

    'For the descriptive survey component, a structured questionnaire based on the Technology Acceptance Model was used to evaluate user acceptance of the developed application. The questionnaire measured four constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. The instrument used a five-point Likert scale, where 5 indicates Very Satisfactory, 4 indicates Satisfactory, 3 indicates Neutral, 2 indicates Poor, and 1 indicates Very Poor. The questionnaire is included in the appendices of the manuscript.':
    'For the descriptive survey component, a structured questionnaire based on the Technology Acceptance Model was used to evaluate user acceptance of the developed application. The questionnaire measured four constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. The instrument used a five-point Likert scale, where 5 indicates Very Satisfactory, 4 indicates Satisfactory, 3 indicates Neutral, 2 indicates Poor, and 1 indicates Very Poor. The questionnaire is included as Appendix 1: Technology Acceptance Model Questionnaire.',
}

count = 0
for p in doc.paragraphs:
    text = p.text
    if text in replacements:
        for run in p.runs:
            run.text = ''
        p.runs[0].text = replacements[text]
        count += 1

# Replace the final checklist items with only manual/final remaining items.
start_idx = None
for i, p in enumerate(doc.paragraphs):
    if p.text.strip() == 'Items to Finalize Before Submission':
        start_idx = i
        break

if start_idx is not None:
    # Clear old bullets after heading
    for p in doc.paragraphs[start_idx+1:]:
        p.clear()
    remaining = [
        '• Final system architecture figure number and caption will be edited manually by the researcher once the figure is inserted in the manuscript.',
        '• Encode the actual survey results and compute the weighted mean per item, per construct, and overall degree of acceptance for Chapter 4 reporting.'
    ]
    # Reuse the first two cleared paragraph slots if available
    slots = doc.paragraphs[start_idx+1:start_idx+1+len(remaining)]
    for p, text in zip(slots, remaining):
        r = p.add_run(text)
        r.font.name = 'Arial'
        r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
        r.font.size = Pt(11)
    # Remove text from any extra empty checklist paragraphs already cleared; keep harmless blanks.

for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        run.font.name = 'Arial'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
        if run.font.size is None:
            run.font.size = Pt(11)

doc.save(OUT)
print(f'updated={OUT.resolve()}')
print(f'replacements={count}')

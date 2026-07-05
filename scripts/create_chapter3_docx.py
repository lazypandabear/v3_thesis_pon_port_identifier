from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path

OUT = Path('deliverables/chapter3_methodology_geometry_aware_pon.docx')
OUT.parent.mkdir(parents=True, exist_ok=True)

TITLE = 'METHODOLOGY'

sections = [
    ('Research Design', [
        'This study adopts a mixed-methods research design consisting of an experimental component and a descriptive survey component. The experimental component evaluates the technical performance of the proposed geometry-aware, vision-based artificial intelligence system in localizing Network Access Point (NAP) reference points, inferring the complete port array, classifying physical port states, and comparing the results with inventory records. The descriptive survey component measures the degree of user acceptance of the developed application using a Technology Acceptance Model (TAM)-based questionnaire.',
        'The experimental component is structured to answer the first three research questions, which focus on the technical performance of the proposed system in terms of accuracy, precision, and inventory matching. The descriptive survey component addresses the fourth research question, which concerns the degree of acceptance of the developed application among intended users such as plant records personnel, field technicians, and network engineers who are familiar with NAP port records, field operations, or network inventory validation.',
        ('Experimental Design', 'The experimental design was used to evaluate the performance of the proposed geometry-aware vision system across three sequential tasks: (1) four-point localization of the NAP side-face reference points, (2) inference and classification of the complete 24-port array using geometric priors, and (3) matching of inferred physical port states against records in the NAP Ports Inventory Database. The experiment was conducted in a controlled environment using a physical NAP model configured to represent the target deployment structure, including enclosure geometry, splitter layout, port arrangement, and realistic viewing constraints.'),
        ('Performance Evaluation for Research Question 1', 'To answer the first research question, the system’s ability to detect four critical reference points on the side face of the NAP enclosure was evaluated. These reference points correspond to the top-right, bottom-right, bottom-left, and top-left points of the side-face geometry and serve as the foundation for geometric reconstruction. The detected reference points were compared against manually annotated ground truth labels. Performance was measured using localization-related metrics such as precision, recall, mean average precision, and other applicable accuracy indicators generated during model training and validation.'),
        ('Performance Evaluation for Research Question 2', 'To answer the second research question, the system’s ability to infer and classify the complete NAP port array was evaluated. Instead of detecting every individual port directly, the system reconstructs the full port layout from the detected NAP geometry and known physical priors. The target NAP layout used in the study consists of two stacks and twelve rows, producing a complete 24-port array. Each inferred port region was cropped and classified into an operationally meaningful status class. Performance was assessed using classification accuracy, precision, and related validation metrics.'),
        ('Performance Evaluation for Research Question 3', 'To answer the third research question, the inferred physical port states were compared with corresponding logical records stored in the NAP Ports Inventory Database. Each physical prediction was mapped to an inventory-equivalent status before comparison. Occupied ports were interpreted as active, while vacant ports with or without dust caps were interpreted as available. Each port was then evaluated as aligned or mismatched based on consistency between the visual prediction and the inventory record. The resulting agreement rate was used to determine the level of inventory matching.'),
        ('Descriptive Survey Design', 'The descriptive survey design was used to assess the degree of acceptance of the developed application by the intended users. A structured TAM-based questionnaire was administered after the respondents were introduced to, allowed to evaluate, or shown the workflow of the developed application. The survey measured perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. Responses were collected using a five-point Likert scale and analyzed using descriptive statistics, particularly weighted mean and verbal interpretation, to determine the overall degree of acceptance of the developed application.'),
    ]),
    ('Sources of Data', [
        'The study utilized experimental data, inventory data, and survey data to answer the research questions.',
        ('NAP Port Images', 'Images of the NAP model were captured using a researcher-configured camera under controlled experimental conditions. The images represented the physical appearance of NAP ports and were used for reference-point annotation, geometric reconstruction, port-region cropping, and port-status classification.'),
        ('Camera Calibration Data', 'Camera calibration images were captured using a chessboard calibration pattern. These images were processed using OpenCV to estimate the camera intrinsic parameters, including focal lengths, principal point, and lens distortion coefficients. The calibration parameters were used to improve geometric consistency during image undistortion, projection, and port-region inference.'),
        ('Annotated Vision Dataset', 'The annotated dataset consisted of manually labeled NAP side-face reference points and manually labeled port crops. The side-face annotations were used to train and evaluate the four-point localization model, while the labeled port crops were used to train and evaluate the port-status classification model.'),
        ('NAP Ports Inventory Database', 'A simulated NAP Ports Inventory Database was used to represent logical inventory records. The database contained port identifiers and corresponding inventory statuses used as the reference for comparing physical predictions against logical records. The database was used for experimental inventory-matching validation only and did not directly modify any live operational system.'),
        ('Survey Responses', 'Survey responses were collected from the intended users of the developed application. The respondents were selected through purposive sampling because they were expected to have relevant familiarity with NAP port records, field operations, or network inventory validation. The final manuscript should specify the actual number of respondents, respondent groupings, and date or period of survey administration.'),
    ]),
    ('Research Instrument', [
        'This study utilized both experimental and survey-based research instruments to collect and measure data relevant to the objectives of the research.',
        ('Digital Camera and NAP Physical Model', 'A digital camera was used to capture images of the physical NAP model. The physical NAP model served as the controlled experimental object and represented the target NAP configuration used in the study.'),
        ('Camera Calibration Pattern and OpenCV Calibration Routine', 'A printed chessboard calibration pattern and an OpenCV-based calibration routine were used to estimate the intrinsic camera parameters. The calibration process supported geometric consistency between the two-dimensional captured image and the inferred port geometry.'),
        ('Computer Vision Annotation Tool', 'The Computer Vision Annotation Tool (CVAT) was used to annotate side-face reference points for the pose-localization dataset. The annotated labels served as ground truth for model training and evaluation.'),
        ('Geometry-Aware Vision-Based Application', 'The primary experimental instrument was the developed geometry-aware, vision-based application. The application performs NAP side-face localization, geometry-aware port-array inference, port-region cropping, port-status classification, inventory matching, and audit-report generation.'),
        ('NAP Ports Inventory Database', 'The NAP Ports Inventory Database served as the reference instrument for validating the agreement between AI-predicted physical port states and logical inventory records. It was used to compute matched and mismatched port records during the audit process.'),
        ('Technology Acceptance Model Questionnaire', 'For the descriptive survey component, a structured questionnaire based on the Technology Acceptance Model was used to evaluate user acceptance of the developed application. The questionnaire measured four constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. The instrument used a five-point Likert scale, where 5 indicates Very Satisfactory, 4 indicates Satisfactory, 3 indicates Neutral, 2 indicates Poor, and 1 indicates Very Poor. The questionnaire is included in the appendices of the manuscript.'),
    ]),
    ('Data Generation Procedure', [
        'The data generation procedure was conducted through systematic phases to ensure that the experimental and survey data were collected and processed consistently.',
        ('Phase 1: Preparation of the Physical NAP Model', 'The researchers prepared a physical NAP model configured to represent the target telecommunications environment. The model included the relevant enclosure structure, splitter arrangement, and port layout needed for the study. This setup enabled repeatable image capture and controlled evaluation of the proposed system.'),
        ('Phase 2: Image Acquisition', 'NAP images were captured under controlled conditions using the selected camera. Images were taken from viewpoints intended to approximate realistic field observation conditions during installation, maintenance, or audit activities. The captured images served as the basis for annotation, model training, and system testing.'),
        ('Phase 3: Camera Calibration', 'Camera intrinsic calibration was performed using a chessboard-based calibration method implemented in OpenCV. The camera captured multiple views of the chessboard pattern, and the resulting calibration parameters were used to undistort images and support consistent geometric projection.'),
        ('Phase 4: Image Annotation', 'The NAP side-face reference points were manually annotated using CVAT. These four reference points defined the visible side-face geometry of the NAP enclosure. Port crops generated from the projected port grid were also labeled according to their physical status, namely occupied, vacant with dust cap, vacant without dust cap, or unknown.'),
        ('Phase 5: Model Training', 'A pose-based model was trained to detect the four NAP side-face reference points. A separate image classification model was trained to classify the physical status of inferred port regions. Training parameters such as input size, number of epochs, and batch size were selected based on the requirements of each task and the available computing resources.'),
        ('Phase 6: Geometry-Aware Port Array Inference', 'After the four reference points were detected, the system used the known NAP geometric priors to reconstruct the target port arrangement. The geometric model projected a structured array of port regions corresponding to the expected 24-port NAP layout. The projected regions were used as the basis for port cropping and classification.'),
        ('Phase 7: Port Status Classification', 'Each inferred port region was cropped from the NAP image and processed by the trained classifier. The classifier assigned each crop to one of the defined physical port-status classes. The resulting predictions, confidence scores, and port identifiers were stored for audit reporting.'),
        ('Phase 8: Inventory Matching and Audit Report Generation', 'The predicted physical status of each port was mapped to an inventory-equivalent status and compared with the corresponding record in the NAP Ports Inventory Database. The system generated an audit output containing the visual overlay, port-level predictions, confidence values, inventory status, and alignment or mismatch result.'),
        ('Phase 9: Survey Administration', 'After the developed application was introduced, demonstrated, or evaluated by the respondents, the TAM-based questionnaire was administered. The collected responses were encoded and summarized for descriptive statistical analysis. The final manuscript should include the actual respondent count, respondent profile, survey administration procedure, and encoded results.'),
    ]),
    ('Ethical Considerations', [
        'Ethical considerations were observed to ensure the integrity, safety, and credibility of the research process.',
        ('Informed Consent', 'All survey respondents were informed about the purpose of the study, the nature of their participation, and the intended use of the survey responses. Participation was voluntary, and respondents were allowed to decline or withdraw from participation.'),
        ('Privacy and Confidentiality', 'Survey responses were treated with confidentiality. Personal identifiers were not required in the analysis unless necessary for authorized validation, and any identifying information was kept separate from the summarized results. Only aggregated survey results were reported in the manuscript.'),
        ('Data Security', 'Research files, survey responses, model outputs, and database files were stored securely and accessed only by authorized persons involved in the study. The simulated inventory database was used for research evaluation and did not expose or modify live operational records.'),
        ('Non-Maleficence', 'The study was designed to avoid harm to respondents, company operations, and customers. The developed system was evaluated as an audit-support tool and was not used to make autonomous operational changes to live network records.'),
        ('Data Integrity', 'The researcher maintained transparency in data collection, annotation, training, testing, and analysis. Fabrication, manipulation, or selective reporting of results was avoided. Experimental limitations and possible sources of error were acknowledged in the interpretation of findings.'),
        ('Responsible Use of Artificial Intelligence', 'The AI outputs generated by the system were treated as decision-support information rather than final operational determinations. Low-confidence predictions, ambiguous visual conditions, and inventory mismatches require human verification before any operational action is taken.'),
    ]),
    ('Data Case Analysis', [
        'The data analysis procedures were aligned with the research questions of the study. Experimental data were analyzed using model-performance metrics and inventory agreement measures, while survey data were analyzed using descriptive statistics.',
        ('Analysis for Research Question 1', 'For four-point localization, the predicted reference points were evaluated against manually annotated ground truth labels. Model output metrics such as precision, recall, mean average precision at 50 percent threshold, and mean average precision across threshold ranges were used to determine the localization performance. Where available, keypoint error measures may also be computed to assess the distance between predicted and ground truth reference points.'),
        ('Analysis for Research Question 2', 'For port-array inference and classification, the system output was evaluated based on the correctness of the generated port regions and the classification of physical port status. Classification performance was analyzed using accuracy, precision, recall, F1-score, confusion matrix, and validation loss where available. The results were interpreted in relation to the ability of the geometry-aware method to reconstruct and classify the complete NAP port array.'),
        ('Analysis for Research Question 3', 'For inventory matching, each predicted physical port state was mapped to an equivalent inventory status and compared with the corresponding database record. The number of aligned and mismatched records was counted. The inventory agreement rate was computed using the formula: Inventory Agreement Rate = Number of Matched Ports / Total Number of Evaluated Ports × 100. Mismatches were interpreted as audit discrepancies requiring verification, not automatically as classifier errors.'),
        ('Analysis for Research Question 4', 'For the user-acceptance survey, the weighted mean was computed for each TAM item and construct. The construct-level weighted means were then interpreted using a predefined verbal interpretation scale. The overall degree of acceptance was computed by obtaining the grand weighted mean across all constructs.'),
    ]),
    ('Proposed System Architecture', [
        'The proposed system architecture integrates image acquisition, geometry-aware vision processing, inventory comparison, and audit reporting. The architecture is designed to support the identification and validation of NAP port status while preserving human review for operational decisions.',
        ('Image Capture Module', 'The image capture module obtains a photograph of the NAP using the selected camera or mobile device. The captured image becomes the input for calibration correction, localization, and port-array inference.'),
        ('Camera Calibration and Preprocessing Module', 'This module applies camera calibration parameters to reduce lens distortion and improve geometric consistency. The preprocessed image is passed to the localization model.'),
        ('Four-Point Localization Module', 'This module detects the four side-face reference points of the NAP enclosure. The detected reference points define the geometric orientation and position of the NAP in the captured image.'),
        ('Geometry-Aware Port Inference Module', 'This module uses the detected reference points and known NAP design priors to project the expected full port array. It generates the port regions of interest for classification and audit reporting.'),
        ('Port Status Classification Module', 'This module classifies each inferred port region into the defined physical status classes. The predictions are associated with port identifiers and confidence scores.'),
        ('NAP Ports Inventory Database', 'The inventory database stores logical port records and corresponding inventory statuses. In this study, a simulated database was used for validation. In a future operational implementation, this module may interface with a Network Inventory Management System through a controlled and authorized application programming interface.'),
        ('Audit Reporting and Dashboard Module', 'This module presents the output of the system through a visual overlay and a structured report. The report includes port identifiers, predicted physical status, inventory status, confidence values, and alignment or mismatch indicators. The dashboard may support network engineers, plant records personnel, or field technicians in reviewing discrepancies and prioritizing records for verification.'),
        ('Human Verification Layer', 'The system includes a human verification layer because the AI-generated predictions are intended to support, not replace, technical judgment. Mismatched records and low-confidence predictions should be reviewed by authorized personnel before any operational correction is performed.'),
    ]),
]

metrics_table = [
    ['Research Question', 'Primary Measure', 'Description'],
    ['RQ1', 'Localization precision, recall, and mAP', 'Evaluates the detection of four NAP side-face reference points.'],
    ['RQ2', 'Classification accuracy, precision, recall, and F1-score', 'Evaluates the inferred port regions and their physical status classification.'],
    ['RQ3', 'Inventory agreement rate', 'Evaluates matched versus mismatched physical predictions and inventory records.'],
    ['RQ4', 'Weighted mean and verbal interpretation', 'Evaluates user acceptance based on TAM constructs.'],
]

scale_table = [
    ['Scale Value', 'Range', 'Verbal Interpretation'],
    ['5', '4.21–5.00', 'Very Satisfactory / Very High Acceptance'],
    ['4', '3.41–4.20', 'Satisfactory / High Acceptance'],
    ['3', '2.61–3.40', 'Neutral / Moderate Acceptance'],
    ['2', '1.81–2.60', 'Poor / Low Acceptance'],
    ['1', '1.00–1.80', 'Very Poor / Very Low Acceptance'],
]

def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tc_pr.append(shd)

def set_cell_text(cell, text, bold=False):
    cell.text = ''
    p = cell.paragraphs[0]
    r = p.add_run(text)
    r.font.name = 'Arial'
    r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    r.font.size = Pt(10)
    r.bold = bold

def add_table(doc, data):
    table = doc.add_table(rows=len(data), cols=len(data[0]))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    for i, row in enumerate(data):
        for j, text in enumerate(row):
            cell = table.cell(i, j)
            set_cell_text(cell, text, bold=(i == 0))
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            if i == 0:
                set_cell_shading(cell, 'D9EAF7')
    return table

def add_heading(doc, text, level=1):
    p = doc.add_paragraph()
    p.style = f'Heading {level}'
    run = p.add_run(text)
    run.font.name = 'Arial'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    run.font.size = Pt(11)
    run.bold = True
    return p

def add_para(doc, text, first_line=True):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5) if first_line else None
    p.paragraph_format.line_spacing = 2
    r = p.add_run(text)
    r.font.name = 'Arial'
    r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    r.font.size = Pt(11)
    return p

def add_bold_lead_para(doc, lead, body):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.5)
    p.paragraph_format.line_spacing = 2
    r1 = p.add_run(lead + '. ')
    r1.bold = True
    r1.font.name = 'Arial'
    r1._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    r1.font.size = Pt(11)
    r2 = p.add_run(body)
    r2.font.name = 'Arial'
    r2._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    r2.font.size = Pt(11)
    return p


doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(1)
sec.bottom_margin = Inches(1)
sec.right_margin = Inches(1)
sec.left_margin = Inches(1.5)

styles = doc.styles
styles['Normal'].font.name = 'Arial'
styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
styles['Normal'].font.size = Pt(11)
for style_name in ['Heading 1', 'Heading 2', 'Heading 3']:
    style = styles[style_name]
    style.font.name = 'Arial'
    style._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    style.font.size = Pt(11)
    style.font.bold = True

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 2
r = p.add_run('Chapter 3')
r.bold = True
r.font.name = 'Arial'
r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
r.font.size = Pt(11)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 2
r = p.add_run(TITLE)
r.bold = True
r.font.name = 'Arial'
r._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
r.font.size = Pt(11)

add_para(doc, 'The objective of this study is to develop and evaluate a geometry-aware, vision-based artificial intelligence system for identifying and auditing physical Network Access Point (NAP) ports in Passive Optical Network (PON) infrastructure. This chapter presents the research design, sources of data, research instruments, data generation procedure, ethical considerations, data analysis procedures, and proposed system architecture used to answer the research questions of the study.')

for heading, items in sections:
    add_heading(doc, heading, 1)
    for item in items:
        if isinstance(item, tuple):
            add_bold_lead_para(doc, item[0], item[1])
        else:
            add_para(doc, item)
    if heading == 'Data Case Analysis':
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cap.add_run('Table 1\nSummary of Data Analysis by Research Question')
        rr.bold = True; rr.font.name='Arial'; rr._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial'); rr.font.size=Pt(11)
        add_table(doc, metrics_table)
        add_para(doc, 'For the TAM survey, the following verbal interpretation scale may be used, subject to adviser approval and alignment with the final survey instrument.', first_line=False)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cap.add_run('Table 2\nSuggested Verbal Interpretation Scale for TAM Survey')
        rr.bold = True; rr.font.name='Arial'; rr._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial'); rr.font.size=Pt(11)
        add_table(doc, scale_table)

# add note placeholders
add_heading(doc, 'Items to Finalize Before Submission', 1)
for text in [
    'Actual number of survey respondents and their role distribution.',
    'Final date or period when the survey was administered.',
    'Final verbal interpretation scale approved by the adviser or statistician.',
    'Final system architecture figure number and caption once inserted in the manuscript.',
    'Final appendix reference for the TAM questionnaire and any consent form used.',
]:
    p = doc.add_paragraph(style=None)
    p.paragraph_format.left_indent = Inches(0.25)
    p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.line_spacing = 2
    run = p.add_run('• ' + text)
    run.font.name = 'Arial'
    run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
    run.font.size = Pt(11)

# Save
for paragraph in doc.paragraphs:
    for run in paragraph.runs:
        run.font.name = 'Arial'
        run._element.rPr.rFonts.set(qn('w:eastAsia'), 'Arial')
        if run.font.size is None:
            run.font.size = Pt(11)

doc.save(OUT)
print(OUT.resolve())

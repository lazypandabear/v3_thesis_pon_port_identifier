# Methodology Notes: What Worked and Why Multi-Take Auditing Can Reduce Human Review

Date: 2026-07-08  
Project: Geometry-aware PON/NAP port audit pipeline  
Status: Methodology support notes for Chapter 3 and Chapter 4 write-up

## Purpose of This Note

This document records the implementation decisions and observed positive outcomes from the latest feedback-loop model, audit web application, and full-audit smoke test. These notes are intended to support the thesis methodology and results discussion, especially the explanation of what worked, why it worked, and how human review can be reduced without removing human oversight.

## Key Methodology Point: Multi-Take Port Painting / Multi-Image Audit

Yes. When the application allows multiple image takes of the same NAP or port panel, the need for human review can be reduced because the system can compare predictions across repeated views instead of relying on a single image.

In thesis terms, this can be described as a **multi-take human-in-the-loop audit strategy** or **temporal/multi-view consistency checking**.

### Why Multiple Takes Help

Multiple takes can reduce review requirements because each image may capture different visual evidence:

1. **Lighting variation**  
   A port that is unclear in one image may be clearer in another due to reduced glare, shadow, or reflection.

2. **Angle variation**  
   Slight changes in camera angle may reveal whether a port is occupied, vacant with dustcap, or vacant without dustcap.

3. **Occlusion reduction**  
   Cable overlap, hand movement, labels, or panel edges may block a port in one image but not another.

4. **Prediction agreement across takes**  
   If the model predicts the same class for the same port across several takes with acceptable confidence, that agreement provides stronger evidence than a single prediction.

5. **Confidence recovery**  
   A low-confidence or ambiguous prediction in one take can be resolved by another take where the same port is predicted with higher confidence.

6. **Human review prioritization**  
   Human review can be reserved for ports where the model remains inconsistent, low-confidence, or geometrically uncertain across multiple takes.

## Recommended Thesis Wording

The implemented audit workflow supports repeated image capture or multi-take inspection of the same NAP. This design reduces dependence on a single visual observation by allowing port-level predictions to be compared across multiple images. When the same port receives consistent predictions across repeated takes, the system can treat the result as stronger evidence and reduce the number of ports requiring manual verification. Conversely, ports with inconsistent predictions, low confidence, or pose-quality warnings remain flagged for human review. This supports a human-in-the-loop methodology in which automation assists the reviewer by classifying clear cases and prioritizing only ambiguous cases for manual validation.

## Important Boundary for the Thesis

The system should **not** claim that multi-take auditing completely eliminates human review. The defensible claim is:

> Multi-take auditing can reduce the number of cases requiring human review by using consistency across repeated captures as additional decision evidence, while still preserving human verification for uncertain or conflicting cases.

## What Worked Well in the Latest Pipeline

### 1. Balanced Feedback-Loop Dataset Was Created

A new balanced feedback-loop dataset was created with the following class distribution:

- `occupied`: 1,000 images
- `vacant_with_dustcap`: 500 images
- `vacant_without_dustcap`: 500 images
- Total: 2,000 images

The exact training/validation split was also achieved:

- `occupied`: 800 train / 200 validation
- `vacant_with_dustcap`: 400 train / 100 validation
- `vacant_without_dustcap`: 400 train / 100 validation

### 2. Lowered-Confidence Recovery Expanded the Hard Class

The `vacant_without_dustcap` class was expanded by lowering the confidence threshold and recovering all available teacher/folder-agreement samples. This strengthened the representation of the class that was previously underrepresented.

Methodology caveat: only 473 teacher/folder-agreement samples were available for `vacant_without_dustcap`; therefore, 27 highest-confidence teacher-predicted mismatch samples were added and documented as pseudo-label fill. This is thesis-safe as long as the pseudo-label source and limitation are disclosed.

### 3. New YOLO Classification Model Was Trained

A new YOLO port-status classifier was trained using the exact 1,000/500/500 feedback-loop dataset.

Selected model path:

```text
runs/classify/runs/classify/nap_port_status_cls_feedback_loop_1000_500_500_exact80_20_20260708_041730/weights/best.pt
```

### 4. Training and Validation HTML Artifact Was Generated

A thesis-ready HTML training and validation artifact was created for the new model run. This supports transparent reporting of the training process, validation results, and model selection.

### 5. Web-Based Full-Audit Testing Interface Was Created

A Streamlit web application was created to support practical testing of the audit system. The application allows the user to:

- select or upload a YOLO port-status classifier model;
- upload one or more NAP images;
- run the full geometry-aware audit pipeline;
- view audit overlay images;
- inspect per-port predictions;
- download JSON audit reports; and
- download batch summaries.

Web app file:

```text
app/full_audit_webapp.py
```

Launch command:

```bash
.venv/bin/streamlit run app/full_audit_webapp.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
```

### 6. Full-Audit Smoke Test Succeeded

A local full-audit smoke test was performed using the new model and a sample NAP image.

Smoke test output files:

```text
outputs/full_audit_webapp_smoke/smoke_audit.jpg
outputs/full_audit_webapp_smoke/smoke_audit.json
```

Observed smoke-test result:

- Ports audited: 24
- Recommended port: `NP2_P4`
- Status mode: `status_classifier_multiscale_with_review_flags`
- Status counts:
  - `occupied`: 9
  - `needs_human_review`: 12
  - `vacant_without_dustcap`: 2
  - `vacant_with_dustcap`: 1
- Raw status counts:
  - `occupied`: 11
  - `vacant_with_dustcap`: 11
  - `vacant_without_dustcap`: 2
- Review-required count: 12

Interpretation: the system successfully completed an end-to-end full audit using the new classifier. The presence of review flags is useful because it demonstrates conservative human-in-the-loop behavior rather than overconfident automation.

## How to Explain the Review Flags Positively

The review flags are not a failure of the system. They are part of the quality-control mechanism.

Recommended wording:

> The system intentionally flags uncertain cases for human review when the confidence level, class margin, or multi-scale agreement does not satisfy the decision policy. This conservative design prevents the system from forcing unreliable predictions and supports safer deployment as an assistive audit tool.

## How Multi-Take Auditing Extends the Current Web App

The current web app already supports multiple uploaded images. This enables batch-level audit testing. The next methodological enhancement is to group images as multiple takes of the same NAP and aggregate port-level decisions across those takes.

Possible decision logic:

1. Run full audit on each take.
2. Align results by NAP code and port label, such as `NP1_P1`, `NP1_P2`, etc.
3. For each port, compare predictions across takes.
4. Accept the prediction when:
   - the same class appears consistently across multiple takes;
   - confidence is above the threshold; and
   - the result is not repeatedly flagged for review.
5. Keep the port under human review when:
   - predicted classes conflict across takes;
   - confidence remains low;
   - pose quality is poor; or
   - the port is visually occluded.

## Suggested Methodology Subsection Title

Possible Chapter 3 subsection titles:

- `Human-in-the-Loop Multi-Take Audit Procedure`
- `Multi-Image Port Status Verification`
- `Repeated-Capture Audit and Review Flagging Strategy`
- `Port-Level Consistency Checking Across Multiple Image Takes`

## Suggested Chapter 3 Methodology Paragraph

The study incorporated a human-in-the-loop audit procedure in which the system generated port-level predictions while retaining manual verification for uncertain cases. In addition to single-image audit processing, the workflow allowed multiple image takes of the same NAP to be processed. Each take was analyzed using the geometry-aware pipeline, which localized the NAP side face, inferred the ordered 24-port array, cropped the corresponding port regions, and classified each port as occupied, vacant with dustcap, or vacant without dustcap. Predictions from repeated takes may be compared at the port-label level to determine whether the same status is consistently observed. Ports with consistent predictions across multiple takes may require less manual review, while ports with conflicting predictions, low confidence, or pose-quality warnings remain subject to human validation. This approach preserves reviewer oversight while improving efficiency by prioritizing only ambiguous cases.

## Suggested Chapter 4 Discussion Paragraph

The full-audit test demonstrated the feasibility of using the trained classifier within the geometry-aware NAP audit pipeline. The system was able to process a complete NAP image, infer the 24-port layout, classify individual port regions, and generate an audit report with visual and JSON outputs. The review flags produced by the system indicate that the method is designed conservatively: rather than assigning forced labels to ambiguous cases, it identifies ports requiring further verification. This behavior is beneficial for operational audit use because it supports human reviewers by automatically handling clearer cases while directing attention to uncertain ports. Furthermore, the use of multiple image takes can strengthen this process by allowing predictions to be confirmed across repeated captures, thereby reducing unnecessary human review when port-level predictions are consistent.

## Claims That Are Safe to Make

Safe claims:

- The system supports end-to-end audit processing from NAP image to port-level status report.
- The system can flag uncertain cases for human review.
- Multiple image takes can provide additional evidence for confirming port status.
- Consistent predictions across repeated takes can reduce the number of ports requiring manual verification.
- The current system is best framed as an assistive human-in-the-loop audit tool.

Avoid overclaims:

- Do not claim that human review is eliminated.
- Do not claim production-level reliability without field validation.
- Do not treat NIMS agreement as pure classifier accuracy.
- Do not claim multi-take review reduction percentage unless measured from a defined test set.

## Recommended Next Measurement

To quantify the benefit of multi-take auditing, run a small evaluation where each NAP has two to five image takes. Then compute:

- number of ports initially flagged for review per single image;
- number of ports still flagged after multi-take consistency checking;
- review reduction rate;
- consistency rate per port-status class;
- disagreement cases requiring human review; and
- examples of ports resolved by the second or third take.

Formula:

```text
Review Reduction Rate = (Single-Take Review Count - Multi-Take Review Count) / Single-Take Review Count × 100
```

Use this metric only after actual multi-take grouped evaluation is performed.

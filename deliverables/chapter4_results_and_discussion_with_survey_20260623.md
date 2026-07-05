# CHAPTER 4

# RESULTS AND DISCUSSION

This chapter presents the experimental and descriptive survey results of the proposed geometry-aware vision-based system for PON/NAP port identification and audit support. The experimental component evaluates reference-point localization, complete port-array inference, port-status classification, and inventory comparison. The descriptive survey component presents user acceptance results based on the Technology Acceptance Model (TAM).

## 4.1 Overview of the Evaluation

The evaluation was organized according to the research questions of the study. The first part measured the technical performance of the proposed system using available experimental artifacts, including pose-estimation results, port-status classifier results, regenerated port-region datasets, mobile API audit outputs, and a baseline comparison against a traditional direct object-detection approach. The second part analyzed the TAM-based survey responses from intended users.

The survey was answered by 9 respondents from the Plant Records Engineering and Inventory Audit Team. Their relevant work experience ranged from 2 to 15 years, with a mean of 6.89 years. The survey was administered from June 15 to 19, 2026, using the questionnaire presented in Appendix 1: Technology Acceptance Model Questionnaire.

## 4.2 Results for Research Question 1: Localization of NAP Reference Points

Research Question 1 asked: To what extent can the proposed system localize the required NAP reference points needed to infer the physical port layout?

The geometry-aware method depends on the localization of four side-face reference points of the NAP terminal. These reference points serve as the geometric basis for reconstructing the NAP side face and projecting the expected port regions. The pose-estimation model was trained and evaluated using the blur-filtered pose dataset.

| Metric | Final Validation Result | Epoch |
| --- | --- | --- |
| Precision | 99.80% | 80 |
| Recall | 100.00% | 80 |
| mAP50 | 99.50% | 80 |
| mAP50-95 | 99.50% | 80 |

The pose model achieved a final keypoint precision of 99.80%, recall of 100.00%, mAP50 of 99.50%, and mAP50-95 of 99.50%. These results indicate that the side-face reference points were localized consistently on the validation set. This supports the feasibility of using a geometry-aware approach instead of relying only on independent port-box detection.

## 4.3 Results for Research Question 2: Port-Array Inference and Status Classification

Research Question 2 asked: What is the performance of the proposed system in inferring the complete port array and classifying the physical status of each NAP port?

The regenerated processing pipeline attempted 123 images and successfully processed 123 images, with 0 failed images. This produced 2952 regenerated port crops and 2952 manifest rows for downstream classifier development and evaluation.

| Dataset Measure | Result |
| --- | --- |
| Images attempted | 123 |
| Images successfully processed | 123 |
| Images failed | 0 |
| Regenerated port crops | 2952 |
| Manifest rows | 2952 |
| Usable labeled samples | 2939 |

| Class | Train Samples | Validation Samples |
| --- | --- | --- |
| occupied | 3000 | 238 |
| vacant_with_dustcap | 3000 | 319 |
| vacant_without_dustcap | 3000 | 73 |

| Classifier Run | Best Top-1 Accuracy | Best Top-5 Accuracy | Training Reference |
| --- | --- | --- | --- |
| Latest augmented/balanced classifier | 98.57% | 100.00% | 31 completed epochs |
| Earlier balanced classifier | 83.47% | 100.00% | 80 completed epochs |
| Blur-filtered classifier | 81.77% | 100.00% | 100 completed epochs |

The latest selected augmented and balanced classifier achieved a validation Top-1 accuracy of 98.57 percent and a Top-5 accuracy of 100.00 percent. This was higher than the earlier balanced classifier and the blur-filtered classifier. The improvement suggests that dataset balancing and augmentation helped the model distinguish among occupied ports, vacant ports with dust cap, and vacant ports without dust cap.

For thesis interpretation, the Top-1 accuracy is the more relevant indicator because the application outputs one final status label per inferred port. The Top-5 accuracy is less discriminating in this three-class classification task, but it confirms that the correct class was included among the model outputs throughout validation.

## 4.4 Comparison with Traditional Direct Object Detection

A comparison experiment was conducted against a traditional direct object-detection approach. The comparison used 56 validation images containing 1,344 ground-truth port boxes. The traditional detector produced variable numbers of predicted port boxes per image, while the geometry-aware method generated the expected 24 port regions for every successfully localized image.

| Measure | Traditional Direct Object Detection | Geometry-Aware Localization |
| --- | --- | --- |
| Validation images | 56 | 56 |
| Ground-truth boxes | 1344 | 1344 |
| Predicted boxes/regions | 1411 | 1344 |
| Images with exactly 24 predictions | 8 | 56 |
| Exact 24-port image rate | 14.29% | 100.00% |
| Mean processing time per image | 137.84 ms | 233.92 ms |
| FPS | 7.25 | 4.28 |

| Metric at IoU 0.50 | Traditional Direct Object Detection | Geometry-Aware Localization |
| --- | --- | --- |
| Precision | 85.68% | 21.88% |
| Recall | 89.96% | 21.88% |
| F1-score | 87.77% | 21.88% |
| Mean matched IoU | 73.24% | 62.37% |

The traditional object detector achieved stronger IoU-based bounding-box matching because it was trained to predict axis-aligned boxes that directly resemble the validation annotations. However, it produced 1,411 predictions for 1,344 ground-truth boxes and generated exactly 24 predictions in only 8 of 56 images, equivalent to an exact 24-port image rate of 14.29 percent. In contrast, the geometry-aware approach generated exactly 24 port regions for all 56 validation images, equivalent to 100.00 percent structural completeness.

This distinction is important for the audit use case. A NAP audit workflow requires every expected physical port position to be represented in the correct order. Therefore, even if the traditional detector performs better under bounding-box IoU evaluation, the geometry-aware method is more aligned with the operational requirement of deterministic 24-port coverage and ordered port comparison.

## 4.5 Inventory Matching and Audit Agreement

Research Question 3 asked: What is the level of agreement between the predicted physical port states and the corresponding records in the NAP Ports Inventory Database?

The mobile API audit output compared predicted physical port states with corresponding logical inventory records. In the single full-audit smoke comparison, the current default classifier generated 24 port records, with 16 aligned records and 8 mismatches. This corresponds to an audit agreement rate of 66.67 percent for that audit sample. The legacy classifier generated 20 aligned records and 4 mismatches, corresponding to 83.33 percent agreement on the same smoke-comparison setup.

| Audit Output | Ports Audited | Aligned Records | Mismatched Records | Agreement Rate | Status Distribution |
| --- | --- | --- | --- | --- | --- |
| Current default classifier | 24 | 16 | 8 | 66.67% | occupied: 9, vacant_without_dustcap: 12, vacant_with_dustcap: 3 |
| Legacy classifier reference | 24 | 20 | 4 | 83.33% | occupied: 13, vacant_with_dustcap: 7, vacant_without_dustcap: 4 |

The inventory agreement rate should be interpreted as an audit agreement result rather than direct AI classification accuracy. A mismatch may indicate that the model prediction is incorrect, but it may also indicate a real discrepancy between the physical NAP condition and the logical inventory record. For example, a visually occupied port recorded as available may represent undocumented usage, outdated records, or delayed updating after field activity. Conversely, a visually vacant port recorded as active may indicate stale service records, abandoned connections, or port-mapping errors.

Accordingly, the inventory comparison component should be interpreted as an audit-support mechanism. It is designed to flag records for verification and cleanup rather than replace field validation or official inventory governance.

## 4.6 Results for Research Question 4: User Acceptance of the Developed Application

Research Question 4 asked: What is the degree of user acceptance of the developed application among intended users based on the Technology Acceptance Model?

The descriptive survey was administered to 9 respondents from the Plant Records Engineering and Inventory Audit Team from June 15 to 19, 2026. The respondents evaluated the developed system using a TAM-based questionnaire with Likert-scale indicators grouped into perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. Weighted means were interpreted using the following scale: 4.21–5.00 = Strongly Agree / Very High Acceptance; 3.41–4.20 = Agree / High Acceptance; 2.61–3.40 = Neutral / Moderate Acceptance; 1.81–2.60 = Disagree / Low Acceptance; and 1.00–1.80 = Strongly Disagree / Very Low Acceptance.

| TAM Construct | Number of Items | Weighted Mean | Verbal Interpretation | Acceptance Level |
| --- | --- | --- | --- | --- |
| Perceived Ease of Use | 5 | 4.40 | Strongly Agree | Very High Acceptance |
| Perceived Usefulness | 5 | 4.49 | Strongly Agree | Very High Acceptance |
| Attitude Toward Using the System | 5 | 4.51 | Strongly Agree | Very High Acceptance |
| Behavioral Intention to Use the System | 4 | 4.33 | Strongly Agree | Very High Acceptance |
| Overall User Acceptance | 19 | 4.44 | Strongly Agree | Very High Acceptance |

The overall weighted mean of the TAM survey was 4.44, interpreted as Strongly Agree with a Very High Acceptance level. This indicates that the respondents generally accepted the developed application as useful, easy to use, and appropriate for supporting NAP port identification and audit-related activities.

### 4.6.1 Perceived Ease of Use

The perceived ease of use construct obtained a weighted mean of 4.40, interpreted as Strongly Agree with Very High Acceptance. The highest-rated item under this construct was that users can easily understand the interface of the system, with a mean of 4.78. The lowest-rated item was that the system does not require rigid or extensive training before use, with a mean of 4.00. This suggests that the interface was generally considered understandable and user-friendly, although some orientation or procedural familiarization may still be beneficial before operational use.

### 4.6.2 Perceived Usefulness

The perceived usefulness construct obtained a weighted mean of 4.49, interpreted as Strongly Agree with Very High Acceptance. Respondents strongly agreed that the system improves job performance in checking or auditing NAP port status and that it supports NAP port identification and audit activities. This result is consistent with the intended role of the system as a decision-support and audit-assistance tool for Plant Records Engineering and Inventory Audit work.

### 4.6.3 Attitude Toward Using the System

The attitude toward using the system construct obtained a weighted mean of 4.51, interpreted as Strongly Agree with Very High Acceptance. The highest-rated indicator in this construct was that the system makes work more interesting and organized, with a mean of 4.78. This finding suggests that the respondents viewed the application not only as technically useful but also as a positive tool for organizing audit-related work.

### 4.6.4 Behavioral Intention to Use

The behavioral intention to use construct obtained a weighted mean of 4.33, interpreted as Strongly Agree with Very High Acceptance. Respondents indicated that they intend to use the system frequently when performing or assisting NAP port audits, will try to use it whenever applicable, plan to continue using it if available, and expect its use to continue for NAP port identification and audit-related tasks.

### 4.6.5 Item-Level Survey Results

| Item | Indicator | Weighted Mean | Verbal Interpretation | Acceptance Level |
| --- | --- | --- | --- | --- |
| 1.1 | The user can easily understand the interface of the system. | 4.78 | Strongly Agree | Very High Acceptance |
| 1.2 | The system is user-friendly and promotes convenience. | 4.67 | Strongly Agree | Very High Acceptance |
| 1.3 | The navigation of the system provides a smooth user experience. | 4.33 | Strongly Agree | Very High Acceptance |
| 1.4 | Using the system is flexible when encoding or submitting NAP-related data. | 4.22 | Strongly Agree | Very High Acceptance |
| 1.5 | The system does not require rigid or extensive training before use. | 4.00 | Agree | High Acceptance |
| 2.1 | The system improves job performance in checking or auditing NAP port status. | 4.67 | Strongly Agree | Very High Acceptance |
| 2.2 | The system increases productivity by reducing manual checking or documentation effort. | 4.22 | Strongly Agree | Very High Acceptance |
| 2.3 | The system enhances effectiveness in identifying occupied and vacant NAP ports. | 4.44 | Strongly Agree | Very High Acceptance |
| 2.4 | The system makes the NAP port audit process easier to perform. | 4.56 | Strongly Agree | Very High Acceptance |
| 2.5 | Overall, the system is useful in supporting NAP port identification and audit activities. | 4.56 | Strongly Agree | Very High Acceptance |
| 3.1 | I like working with the system. | 4.44 | Strongly Agree | Very High Acceptance |
| 3.2 | Using the system is a good idea for assisting NAP port identification and audit. | 4.44 | Strongly Agree | Very High Acceptance |
| 3.3 | The system makes the work more interesting and organized. | 4.78 | Strongly Agree | Very High Acceptance |
| 3.4 | Working with the system is convenient and engaging. | 4.33 | Strongly Agree | Very High Acceptance |
| 3.5 | I feel comfortable using the system. | 4.56 | Strongly Agree | Very High Acceptance |
| 4.1 | I intend to use the system frequently when performing or assisting NAP port audits. | 4.33 | Strongly Agree | Very High Acceptance |
| 4.2 | I will try to use the system whenever it is applicable to my work. | 4.33 | Strongly Agree | Very High Acceptance |
| 4.3 | I plan to continue using the system in the future if it becomes available. | 4.33 | Strongly Agree | Very High Acceptance |
| 4.4 | I expect my use of the system to continue for NAP port identification and audit-related tasks. | 4.33 | Strongly Agree | Very High Acceptance |

## 4.7 Synthesis of Findings

The experimental results and survey findings support the feasibility and acceptability of the proposed geometry-aware vision-based system. The pose-estimation component demonstrated strong reference-point localization, which allowed the system to infer a complete 24-port layout. The latest selected classifier achieved high validation accuracy for port-status classification. The comparison with traditional direct object detection showed that direct detection may perform better in axis-aligned bounding-box matching, but the geometry-aware method better satisfies the audit requirement of complete and ordered port coverage.

The inventory comparison results show that the system can identify agreement and mismatch between physical observations and logical inventory records. These mismatches should be treated as audit findings for verification rather than automatic proof of model error. The TAM survey further indicates that intended users perceived the system as easy to use, useful, acceptable, and worth using in future NAP port audit activities.

## 4.8 Summary of Chapter 4 Findings

The proposed geometry-aware system achieved strong NAP side-face reference-point localization, with final pose precision of 99.80%, recall of 100.00%, mAP50 of 99.50%, and mAP50-95 of 99.50%. The regenerated processing pipeline successfully processed 123 images and produced 2952 port crops for classifier development. The latest selected augmented/balanced classifier achieved 98.57 percent Top-1 validation accuracy and 100.00 percent Top-5 validation accuracy.

The baseline comparison showed that the traditional detector achieved stronger bounding-box metrics at IoU 0.50, but it did not consistently produce the expected 24-port structure. The geometry-aware approach achieved 100.00 percent exact 24-port image completeness in the validation comparison, supporting its suitability for structured NAP audit workflows.

The inventory matching component showed that the system can flag aligned and mismatched records between physical port status and inventory status. The user acceptance survey produced an overall weighted mean of 4.44, interpreted as Strongly Agree with Very High Acceptance. Therefore, the Chapter 4 results indicate that the proposed system is technically feasible and positively accepted by the intended users, while still requiring broader field validation, continued dataset expansion, and operational governance before full production deployment.

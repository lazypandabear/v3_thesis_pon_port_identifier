# Chapter 4 and Chapter 5 Draft

Working thesis title: **Identification of Physical Port in Passive Optical Network (PON) with Geometry Aware Vision AI**

Prepared from:
- Chapters 1–3 extracted text: `/home/lazypandabear/thesis_ch1_3_extracted.txt`
- Project directory: `/mnt/c/Users/Dennis/VSCode/thesis_pon_port_identifier`
- Classification results: `runs/classify/nap_port_status_cls_balanced/results.csv`
- Pose/localization results: `runs/pose/nap_side_face_pose_gpu/results.csv`
- Audit output: `audit.json`
- Geometry constants: `constants.yml`

> Note: No completed survey-response dataset for Research Question 4 was found in the working project directory. The RQ4 section below is therefore written as an editable placeholder and should be finalized after the Technology Acceptance Model survey responses are encoded and summarized.

---

# Chapter 4
# RESULTS AND DISCUSSION

This chapter presents the results and discussion of the developed geometry-aware, vision-based artificial intelligence system for identifying and auditing physical Network Access Point (NAP) ports in Passive Optical Network (PON) infrastructure. The presentation follows the research questions stated in Chapter 1 and the evaluation procedures described in Chapter 3. The experimental component evaluates: (1) four-point NAP localization, (2) inference and classification of the complete port array using geometric priors, and (3) matching of predicted physical port states against simulated inventory records. The quantitative user-acceptance component is reserved for the Technology Acceptance Model survey results.

## 4.1 Overview of the Experimental Implementation

The developed system used a geometry-aware computer vision pipeline. First, the system detected four reference points on the side face of the NAP enclosure. In the implementation, these four keypoints correspond to the top-right (TR), bottom-right (BR), bottom-left (BL), and top-left (TL) points of the NAP side-face geometry. These points served as the basis for reconstructing the NAP cuboid and projecting the expected port layout.

The geometry model was constrained by known NAP physical dimensions and layout parameters. The project configuration used the following constants: port length of 13.0 mm, port height of 9.5 mm, port depth of 9.5 mm, horizontal gap of 12.0 mm, vertical gap of 3.0 mm, two stacks, and twelve rows per stack. These parameters produced a complete 24-port grid for the target NAP arrangement.

After port regions were projected, the system cropped each inferred port region and classified the physical state of each port. The three operational classes used by the classifier were: occupied, vacant with dust cap, and vacant without dust cap. For inventory comparison, the system mapped occupied ports to the logical inventory status ACTIVE, while vacant ports with or without dust cap were mapped to AVAILABLE. The predicted statuses were then compared against records stored in the simulated NAP Ports Inventory Database (`test_nims.db`).

## 4.2 Results for Research Question 1: Performance of Four-Point Localization

Research Question 1 asked: *What is the level of performance in identifying the NAP port using a 4-point localization algorithm in terms of accuracy and precision?*

The four-point localization model was trained using YOLOv8n-pose for 200 epochs with an image size of 640 pixels and a batch size of 16. The relevant training artifact is located at `runs/pose/nap_side_face_pose_gpu/results.csv`. The model achieved high detection and keypoint-localization performance.

Key results:
- Best box precision: 100.00% at epoch 13
- Final box precision: 99.86%
- Best box recall: 100.00% at epoch 5
- Final box recall: 100.00%
- Best box mAP50: 99.50%
- Final box mAP50: 99.50%
- Best box mAP50-95: 98.11% at epoch 193
- Final box mAP50-95: 96.87%
- Best pose precision: 100.00% at epoch 110
- Final pose precision: 99.86%
- Best pose recall: 100.00% at epoch 20
- Final pose recall: 100.00%
- Best pose mAP50: 99.50%
- Final pose mAP50: 99.50%
- Best pose mAP50-95: 99.50% at epoch 72
- Final pose mAP50-95: 99.50%

These results indicate that the four-point localization component performed at a very high level under the controlled experimental conditions. The final pose precision of 99.86% and final pose recall of 100.00% show that the model was able to locate the NAP side-face reference points reliably. The pose mAP50-95 result of 99.50% further suggests strong localization consistency across stricter evaluation thresholds.

The findings support the use of a minimal reference-point strategy for reconstructing the NAP geometry. Instead of detecting every individual physical port directly, the system only needed to detect the reference geometry of the enclosure. This validates the assumption in the theoretical and conceptual framework that structured NAP devices can be interpreted using geometric priors once the global shape is localized.

## 4.3 Results for Research Question 2: Performance of Complete Port Array Inference

Research Question 2 asked: *What is the level of performance in identifying the whole array of cuboids given the geometric prior of the target NAP box in terms of accuracy and precision?*

The system inferred the complete NAP port array by projecting the known physical layout from the detected side-face geometry. The constants used for the geometric prior defined a 24-port layout, consisting of two stacks and twelve rows. The port regions were then classified using a YOLOv8n classification model trained for 100 epochs with an image size of 224 pixels and a batch size of 64.

The status classification model was trained using the balanced status dataset located in `status_dataset`. The source label file `dataset/labels.csv` contained 5,544 labeled crop records. The raw label distribution in the source crop dataset was:
- Vacant with dust cap: 3,335 samples
- Occupied: 1,876 samples
- Vacant without dust cap: 174 samples
- Unknown: 159 samples

The classifier training results from `runs/classify/nap_port_status_cls_balanced/results.csv` showed the following:
- Training epochs: 100
- Best Top-1 accuracy: 83.47% at epoch 80
- Final Top-1 accuracy: 81.80%
- Top-5 accuracy: 100.00%
- Final training loss: 0.19073
- Minimum validation loss: 0.38411
- Final validation loss: 0.40309

The best Top-1 accuracy of 83.47% indicates that the system was generally effective in classifying inferred port regions into the correct physical status. The result is meaningful because the classifier operated on port crops generated from the geometry-aware projection process rather than manually isolated ports only. This supports the feasibility of combining geometric inference with deep learning classification for port-array identification.

However, the classification result also indicates room for improvement. The presence of visually similar vacant states, particularly vacant ports with dust caps versus vacant ports without dust caps, may have contributed to classification difficulty. The raw label distribution also shows that vacant without dust cap and unknown classes had fewer samples compared with the dominant vacant with dust cap and occupied classes. Although a balanced training dataset was used, the underlying availability and visual diversity of minority-class samples may still affect the robustness of the trained model.

Overall, the results answer Research Question 2 by showing that the developed system can infer and classify the full port array with moderate-to-high classification accuracy, supported by very strong geometric localization performance.

## 4.4 Results for Research Question 3: Accuracy of Matching Inventory to Predicted Port Arrays

Research Question 3 asked: *What is the level of accuracy of matching the inventory to predicted arrays of cuboid?*

The system produced an audit report using `run_full_audit.py` and generated a structured output file named `audit.json`. The audit evaluated 24 inferred port positions against the simulated NAP inventory database `test_nims.db`. Each physical prediction was mapped to an inventory-equivalent status before comparison. Occupied ports were interpreted as ACTIVE, while vacant with dust cap and vacant without dust cap were interpreted as AVAILABLE.

The audit produced the following overall result:
- Total ports audited: 24
- Aligned with inventory: 13 ports
- Mismatched with inventory: 11 ports
- Inventory matching accuracy: 54.17%

Predicted physical port-status distribution:
- Occupied: 11 ports
- Vacant without dust cap: 8 ports
- Vacant with dust cap: 5 ports

Predicted inventory-equivalent status distribution:
- ACTIVE: 11 ports
- AVAILABLE: 13 ports

NIMS database status distribution:
- AVAILABLE: 15 ports
- ACTIVE: 7 ports
- RESERVED: 2 ports

Mismatch distribution:
- AI=ACTIVE vs NIMS=AVAILABLE: 6 ports
- AI=AVAILABLE vs NIMS=ACTIVE: 3 ports
- AI=ACTIVE vs NIMS=RESERVED: 1 port
- AI=AVAILABLE vs NIMS=RESERVED: 1 port

The 54.17% inventory matching accuracy should be interpreted carefully. A mismatch does not necessarily mean that the AI prediction is wrong; rather, it means that the visually inferred physical condition of the port differs from the simulated inventory record. In the context of the study, such mismatches are important because the purpose of the system is to detect possible inconsistencies between actual field conditions and logical inventory records.

The most common mismatch was AI=ACTIVE vs NIMS=AVAILABLE, occurring in six ports. This means the system visually detected occupied ports even though the inventory database listed them as available. In actual operations, this type of mismatch may indicate undocumented port usage, incorrect port assignment, or outdated inventory records. The second most common mismatch was AI=AVAILABLE vs NIMS=ACTIVE, occurring in three ports. This may indicate inventory records that still show active service even though the physical port appears vacant.

The results demonstrate the system’s value as an audit-support tool. Rather than simply replacing the inventory database, the system provides visual evidence that can flag records requiring verification by field personnel or network administrators. Therefore, even with a 54.17% alignment rate in the test audit, the system successfully identified inventory discrepancies that are operationally relevant.

## 4.5 Results for Research Question 4: Degree of Acceptance of the Developed Application

Research Question 4 asked: *What is the degree of acceptance by the respondents on the developed application?*

The methodology states that user acceptance would be evaluated using a structured questionnaire based on the Technology Acceptance Model. The intended respondent groups are field technicians and network engineers. The instrument measures four constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use.

At the time of this draft, no completed survey-response file was found in the working project directory. Therefore, the following section should be completed after the respondent data are encoded.

Suggested presentation format after survey encoding:
- Number of respondents: [insert value]
- Scale used: 5 = Very Satisfactory, 4 = Satisfactory, 3 = Neutral, 2 = Poor, 1 = Very Poor
- Perceived Ease of Use weighted mean: [insert value], verbal interpretation: [insert interpretation]
- Perceived Usefulness weighted mean: [insert value], verbal interpretation: [insert interpretation]
- Attitude Toward Using weighted mean: [insert value], verbal interpretation: [insert interpretation]
- Behavioral Intention to Use weighted mean: [insert value], verbal interpretation: [insert interpretation]
- Overall acceptance weighted mean: [insert value], verbal interpretation: [insert interpretation]

Editable discussion paragraph:

The user-acceptance evaluation showed that the respondents rated the developed application as [insert verbal interpretation]. Among the Technology Acceptance Model constructs, [insert highest construct] obtained the highest weighted mean, suggesting that respondents particularly recognized the system’s [insert implication]. Meanwhile, [insert lowest construct] obtained the lowest weighted mean, indicating an area that may require improvement before actual deployment. Overall, the results suggest that field technicians and network engineers [accepted / moderately accepted / did not accept] the developed application as a potential tool for assisting NAP port identification and inventory verification.

## 4.6 Summary of Chapter 4 Findings

The experimental results show that the proposed geometry-aware vision system performed strongly in four-point NAP localization, with final pose precision of 99.86%, final pose recall of 100.00%, and final pose mAP50-95 of 99.50%. These results support the feasibility of using a limited set of reference points to reconstruct the structured geometry of a NAP enclosure.

For complete port-array inference and classification, the port-status classifier achieved a best Top-1 accuracy of 83.47%. This indicates that the system can classify inferred port regions with practical accuracy, although further improvement is needed for visually similar and minority classes.

For inventory matching, the system audited 24 ports and found that 13 aligned with the simulated inventory records, while 11 showed mismatches. The resulting 54.17% alignment rate demonstrates the system’s ability to identify discrepancies between physical port observations and logical inventory records. In an operational context, these discrepancies represent actionable audit findings.

The user-acceptance component remains pending until the Technology Acceptance Model survey responses are available.

---

# Chapter 5
# SUMMARY, CONCLUSIONS, AND RECOMMENDATIONS

This chapter presents the summary of findings, conclusions, and recommendations based on the development and evaluation of the geometry-aware, vision-based artificial intelligence system for identifying and auditing NAP ports in PON infrastructure.

## 5.1 Summary of the Study

The study addressed the problem of inaccurate port inventory records in Fiber-to-the-x Passive Optical Network deployments. In conventional operations, NAP port assignments and cable terminations rely heavily on manual documentation and field personnel judgment. Because PON networks are passive, an incorrectly terminated connection can still provide service, allowing port assignment errors to remain undetected until troubleshooting, audit, or service disruption occurs.

To address this problem, the study developed a geometry-aware vision-based AI system that identifies NAP port locations and compares predicted physical port states against inventory records. The system uses a four-point localization model to detect the side-face geometry of the NAP enclosure. It then applies known geometric priors to infer the full 24-port array. Each inferred port region is classified as occupied, vacant with dust cap, or vacant without dust cap. Finally, the predicted physical status is mapped to an inventory-equivalent status and compared with a simulated NAP Ports Inventory Database.

The study used a mixed-methods research design consisting of an experimental component and a quantitative survey component. The experimental component answered the first three research questions using model-performance metrics and inventory audit results. The quantitative survey component was intended to measure user acceptance using Technology Acceptance Model constructs.

## 5.2 Summary of Findings

Based on the available experimental results, the following findings were obtained:

1. For the performance of the four-point localization algorithm, the YOLOv8n-pose model achieved very high performance. The model obtained final pose precision of 99.86%, final pose recall of 100.00%, final pose mAP50 of 99.50%, and final pose mAP50-95 of 99.50%. These findings indicate that the system can reliably detect the four NAP side-face reference points needed for geometry reconstruction.

2. For the performance of complete port-array inference and classification, the YOLOv8n classification model achieved a best Top-1 accuracy of 83.47% and a final Top-1 accuracy of 81.80%. The classifier was trained on the balanced status dataset and evaluated using validation results recorded in the training output. These findings indicate that the system can classify inferred port regions with useful accuracy, although improvements are still needed for difficult or visually similar port-status categories.

3. For inventory matching, the generated audit report evaluated 24 NAP ports. Thirteen ports aligned with the simulated inventory records, while eleven ports were identified as mismatches. The resulting inventory matching accuracy was 54.17%. The most common mismatch was AI=ACTIVE vs NIMS=AVAILABLE, followed by AI=AVAILABLE vs NIMS=ACTIVE. These findings show that the system can identify discrepancies between visual port observations and logical inventory records.

4. For user acceptance, the methodology identified four Technology Acceptance Model constructs: perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use. However, no completed survey-response dataset was located in the project directory during this drafting stage. Therefore, the final user-acceptance findings should be inserted after the survey responses are collected, encoded, and analyzed.

## 5.3 Conclusions

Based on the findings, the following conclusions are drawn:

1. The developed four-point localization approach is effective for identifying the reference geometry of the NAP enclosure. The high pose precision, recall, and mAP values support the conclusion that a minimal set of side-face keypoints can provide a reliable basis for geometry-aware port localization.

2. The use of geometric priors is a feasible approach for reconstructing the complete NAP port array. Instead of requiring direct detection of every individual port, the system can infer the structured port layout from the detected NAP geometry and known physical dimensions. This supports the main premise of the study that structured telecommunications equipment can be interpreted using geometry-aware computer vision.

3. The port-status classifier provides a practical but improvable level of classification performance. The best Top-1 accuracy of 83.47% indicates that the model can recognize port states with useful accuracy, but further training data expansion, improved image acquisition, and additional validation are needed before full operational deployment.

4. The inventory-matching component demonstrates the operational value of the system as an audit-support tool. The detected mismatches between AI-predicted physical states and simulated NIMS records show how the system can help identify possible outdated records, undocumented port usage, or incorrect inventory entries.

5. The developed system should not yet be treated as a fully autonomous replacement for field validation or inventory management systems. Instead, it is best positioned as a decision-support and audit-assistance tool that can help field technicians and network engineers prioritize records for verification.

6. A final conclusion regarding user acceptance cannot yet be made until the Technology Acceptance Model survey responses are available and analyzed.

## 5.4 Recommendations

Based on the results and limitations of the study, the following recommendations are proposed:

1. Expand the training dataset. Additional images should be collected from more NAP units, camera angles, lighting conditions, and field scenarios. This will improve model generalization and reduce overfitting to the controlled experimental setup.

2. Improve minority-class representation. The dataset should include more samples of vacant ports without dust caps and other less frequent physical states. Increasing the visual diversity of underrepresented classes may improve classification accuracy.

3. Validate the system using real field data. Future testing should involve actual NAP installations and real inventory records, subject to company approval, data privacy requirements, and operational safety procedures.

4. Refine inventory-status mapping. The current mapping treats occupied ports as ACTIVE and vacant ports as AVAILABLE. Future versions should account for additional inventory states such as RESERVED, DEFECTIVE, PLANNED, or ADMINISTRATIVELY BLOCKED.

5. Add confidence-based review rules. Predictions with low classification confidence should be flagged for manual review instead of being directly interpreted as final audit results. This is especially important for ports with visually ambiguous status.

6. Integrate the system with operational workflows. The application may be integrated with a Workforce Management system, a Network Inventory Management System, and a dashboard for audit reporting. Such integration should initially be read-only or recommendation-based until sufficient validation is completed.

7. Complete and analyze the user-acceptance survey. The Technology Acceptance Model questionnaire should be administered to field technicians and network engineers. Weighted means and verbal interpretations should be computed for perceived ease of use, perceived usefulness, attitude toward using the system, and behavioral intention to use.

8. Conduct usability testing. In addition to the TAM survey, future work may include task-completion time, error rate, System Usability Scale scoring, and qualitative feedback from users.

9. Strengthen academic reporting. The final manuscript should include confusion matrices, sample audit screenshots, training curves, and selected examples of aligned and mismatched port records as figures or appendices.

10. Consider a larger comparative evaluation. Future researchers may compare the geometry-aware method against direct object detection of individual ports to determine whether the proposed method provides better accuracy, efficiency, or annotation economy.

## 5.5 Proposed Future Work

Future researchers may extend the study by developing a mobile application that guides field technicians during image capture, automatically checks image quality, and uploads audit evidence to a secure server. The system may also be enhanced with active learning, where uncertain predictions are reviewed by human experts and then added back into the training dataset. Another possible direction is the use of multi-view reconstruction or depth-assisted imaging to improve performance under occlusion, glare, or unusual viewing angles.

In the long term, the system may contribute to more accurate PON inventory management by providing visual verification evidence at the point of installation, repair, and audit. This can reduce manual checking, improve troubleshooting efficiency, and support better alignment between physical network conditions and logical inventory records.

---

# Missing Inputs Before Final Submission

The following items are still needed before Chapters 4 and 5 can be considered final:

1. Completed Technology Acceptance Model survey responses from field technicians and network engineers.
2. Number of respondents and respondent profile summary.
3. Weighted mean and verbal interpretation scale for the TAM instrument.
4. Final selected figures for Chapter 4, such as:
   - Pose model training results graph
   - Pose model confusion matrix
   - Classification model training results graph
   - Classification confusion matrix
   - Audit output image (`audit.jpg`)
   - Audit viewer screenshot, if used
5. Adviser-approved interpretation of the inventory matching result, especially whether the 54.17% should be framed as matching accuracy or discrepancy-detection outcome.

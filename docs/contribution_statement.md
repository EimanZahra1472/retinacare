# Contribution statement

Taken from the final report (`P10_Multilabel_Retinal_Disease_Report.pdf`, section 7 "Individual
Contributions"). The report has no "Work carried out" text; section 7 gives only the division of
responsibilities planned in the proposal (Table 7), copied here as it stands.

**Eiman Zahra (521627)**
- AI model development: Dataset exploration and inspection of the MedIMeta structure; Analysis of
  disease labels and the initial dataset exploration; Implementation of the CNN baseline (E0) in
  PyTorch; Preprocessing, normalisation and data augmentation; Participation in DenseNet121
  implementation and review of its training configuration; Preprocessing and augmentation
  experiments (E1 → E2); Error analysis of baseline and proposed-model predictions.
- Web application (RetinaCare): Dashboard; Frontend image upload and preview; Report generation
  module; Analysis history module; FastAPI backend structure and database connectivity; Integration
  of the trained model with the backend for prediction.

**Fatima Ahmad (508587)**
- AI model development: Study of the multi-label task and the label distribution; Support in
  implementing and testing the CNN baseline; Implementation of the DenseNet121 transfer-learning
  model (E1); Class-weighted BCE and focal loss experiments (E3, E4); Model evaluation: macro/micro
  F1, per-label precision, recall, F1, ROC-AUC, PR-AUC; Model comparison and label-wise performance
  analysis; Grad-CAM investigation and implementation.
- Web application (RetinaCare): Image-analysis results interface; Frontend components for
  multi-label prediction scores; Explainable AI module; Grad-CAM integration into the application;
  Eye Health Learning Center; Backend integration support, testing and debugging.

**Joint work (both):** Model training and experiments; baseline vs DenseNet121 comparison;
evaluation of the learning strategies; integration and testing of the complete model and
application; debugging and reproducibility; technical report, presentation, demonstration and viva.

(Report: "Table 7. Division of responsibilities planned in the proposal.")

## Use of AI tools
From the report's "Declaration of AI tool use": "Code: Claude Code was used as a coding assistant
for parts of the implementation, and the AI-usage log is kept in the project repository." The log is
`docs/AI_USAGE.md`.

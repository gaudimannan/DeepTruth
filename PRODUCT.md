# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Assumed primary users are public visitors who want an initial assessment of a suspicious image or video. Confirm this audience before expanding beyond the requested upload-and-result workflow.

## Product Purpose

DeepTruth lets a person submit an image or video and receive a model-generated REAL or FAKE assessment. Success means the upload path is clear, the result is understandable, and limits are visible so the score is not mistaken for certainty.

## Positioning

A research prototype with a usable web demo. The documented local test score is 98.81% accuracy and 99.86% AUC on a held-out split from the same FFHQ/StyleGAN data family used for training. Cross-dataset performance has not yet been measured. The result must not be presented as proof of real-world reliability.

## Operating Context

The current interface is a Gradio app with image and video workflows. Images are passed through YOLO11n person detection with an upper-body crop heuristic and then the RGB+FFT classifier. Video inference samples every tenth frame and averages frame scores. The app currently runs locally with Gradio sharing disabled; public hosting has not been configured.

## Capabilities and Constraints

- Accept an image or video and return a REAL/FAKE verdict with a fake probability.
- The classifier combines EfficientNet-B0 RGB features and an FFT CNN.
- Video verdicts use mean pooling; the model does not analyze temporal consistency.
- Training data is limited to FFHQ real faces and StyleGAN-generated fake faces in the local split.
- The user requires Python commands to use .venv\Scripts\python.exe and model work to use CUDA on the RTX 4060 when available.
- Public hosting, upload size limits, media retention/deletion, and privacy terms are undecided. Do not imply uploads are retained or deleted until the processing behavior is verified.

## Evidence on Hand

- reports/eval_results.json: local test metrics and confusion matrix for 1,178 balanced images.
- reports/ablation_results.json: full, RGB-only, FFT-only, and clean-FFT comparison; FFT-only is substantially weaker.
- reports/methodology.md: architecture, dataset notes, local results, sample-video check, limitations, and future work.
- A FaceForensics benchmark prediction package is prepared, but it has not been submitted and no external benchmark score is available.

## Product Principles

- Make the upload and analysis state obvious for both images and videos.
- Present model output as an estimate, not a definitive authenticity judgment.
- Explain the key evidence limits where people see the result.
- Treat submitted media carefully and define its handling before public deployment.
- Keep the image and video workflows consistent and usable with keyboard and assistive technology.
# Concrete Surface Crack Detection and Structural Health Assessment
## CSE281 Digital Image Processing — Course Project
**Alamein International University | Faculty of Computer Science & Engineering**

[![DIP CI Unit Tests](https://github.com/Youseef3550/concrete-crack-inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/Youseef3550/concrete-crack-inspection/actions)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Tests](https://img.shields.io/badge/tests-17%20passed-brightgreen.svg)
![Tag v1.0](https://img.shields.io/badge/release-v1.0-orange.svg)

Classical image processing only (no learned model): segment cracks in photographs of concrete and
pavement, measure them and give a PASS / MONITOR / FAIL screening decision.

**Live demo:** https://youseef3550-concrete-crack-inspection-appapp-ouq5sb.streamlit.app

## Team and work packages
| Member | Work package | Main files | Experiments run |
| :--- | :--- | :--- | :--- |
| Youssef Sameh | Baselines, test evaluation, Streamlit app and deployment | `src/evaluate.py`, `app/app.py`, `configs/baseline_*.json` | reference run, test evaluation, robustness |
| Mostafa Khateb | Spatial enhancement | `src/enhancement.py` | gamma, kernel size, ablation A1 |
| Saher Rasmy | Restoration and frequency domain | `src/restoration.py`, `src/frequency.py` | D0 × 3 filters, order, A2, restoration PSNR study |
| Amin Elsayed | Segmentation | `src/segmentation.py` | threshold method, C, window, A3 |
| Ahmed Genedy | Morphology, data, metrics, pipeline integration | `src/morphology.py`, `src/data.py`, `src/metrics.py`, `src/pipeline.py`, `src/run_pipeline.py` | SE size × shape, min area, A4–A6, failure analysis |

## Problem and metric
Input: a 480 × 320 RGB photo, converted once to uint8 grayscale. Output: binary crack mask (uint8
{0, 255}), number of components, crack area %, longest component and the decision
(PASS < 0.20 % area; MONITOR 0.20–1.20 % with longest component < 200 px; FAIL otherwise).
Cracks are 1.65 % of the pixels, so pixel accuracy is meaningless; the primary metric is the IoU of
the crack class, TP / (TP + FP + FN).

## Final pipeline (Pipeline C, `configs/pipeline_c.json`)
```mermaid
flowchart LR
    In["Input<br/>uint8 [0,255]"] --> S1["1 Gamma 0.8"]
    S1 -->|"uint8 [0,255]"| S2["2 Butterworth LPF<br/>D0=40, n=2 (DFT)"]
    S2 -->|"uint8 [0,255]"| S3["3 Adaptive Gaussian threshold<br/>17x17, C=4"]
    S3 -->|"binary {0,255}"| S4["4 Ellipse 3x3 closing<br/>+ remove < 20 px"]
    S4 -->|"binary {0,255}"| S5["5 8-connected measurement<br/>PASS / MONITOR / FAIL"]
```
Pipeline A = gamma + linear stretch [20, 230] + global Otsu. Pipeline B = gamma + Butterworth +
adaptive threshold. Pipeline C = B + morphology + measurement. Hole filling is implemented and tested
but not used (it lowered the development IoU).

## Results on the held-out test set (36 images, evaluated once)
| Method | IoU mean ± std | Dice | Precision | Recall | Area error | ms / image |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trivial baseline (threshold 127) | 0.0552 ± 0.0687 | 0.098 | 0.061 | 0.773 | 37.47 % | 0.1 |
| Simple baseline (Otsu + 3×3 opening) | 0.0474 ± 0.0482 | 0.087 | 0.050 | 0.717 | 26.98 % | 4.5 |
| Pipeline A | 0.0303 ± 0.0284 | 0.057 | 0.031 | 0.840 | 45.23 % | 9.1 |
| Pipeline B | 0.1709 ± 0.1121 | 0.278 | 0.209 | 0.593 | 3.44 % | 27.0 |
| **Pipeline C (final)** | **0.2448 ± 0.1366** | **0.375** | **0.338** | 0.568 | **1.86 %** | 39.0 |

Pipeline A is worse than both baselines: global stretching amplifies texture together with the cracks.
Decisions of Pipeline C agree with the decision on the ground-truth masks for 30 / 36 test images.
Robustness (Gaussian noise, 3 seeds): σ = 10 → 0.225, σ = 25 → 0.122, σ = 50 → 0.045.
All tuning used the 82 development images (125 runs in `experiments/experiment_log.csv`).

## Reproduce
```bash
pip install -r requirements.txt
python data/download_data.py          # CrackForest: 118 images + masks
pytest tests -q                       # 17 tests: NumPy vs OpenCV/SciPy + hand-worked examples
python experiments/run_experiments.py # development set only: OFAT, ablations, restoration study
python src/evaluate.py                # test set once: tables, per-image CSVs, robustness, failures
python src/run_pipeline.py --image data/raw/images/001.jpg --output results
streamlit run app/app.py
```

## Repository
```text
configs/        JSON parameters of the 2 baselines and Pipelines A, B, C
data/           download_data.py and dataset description
src/            data, metrics, enhancement, restoration, frequency, segmentation, morphology,
                pipeline, evaluate, run_pipeline
tests/          test_numpy_vs_lib.py (17 tests, run by GitHub Actions)
experiments/    experiment_log.csv, test_set_summary.csv, test_per_image_metrics.csv,
                test_measurements_pipeline_c.csv, test_timing_compression_pipeline_c.csv,
                robustness_study.csv, restoration_study.csv, resolution_graylevel_study.csv,
                failure_analysis.csv, failures/ (stage panels of the 20 worst), figures/
notebooks/      01_image_analysis.ipynb, 02_results.ipynb (executed, with outputs)
app/            Streamlit demo (defaults read from configs/pipeline_c.json)
report/         report.pdf (+ .md, .html), presentation_slides.pdf (+ .html, .md)
```

## NumPy implementations (checked against the library in `tests/`)
2D convolution, mean and Gaussian filters, histogram equalization, median / min / max /
alpha-trimmed filters, Butterworth and Gaussian transfer functions, Sobel magnitude, Otsu threshold,
separable Gaussian for the adaptive threshold, erosion, dilation, hole filling by reconstruction,
component elongation, MSE / PSNR / IoU / Dice and lossless run-length coding.

## AI use
AI coding assistants were used for debugging, the Streamlit deployment and a review of the repository
against the specification; see Section 7 of the report.

## License
MIT. Images from the CrackForest Dataset (Shi et al., 2016), research use.

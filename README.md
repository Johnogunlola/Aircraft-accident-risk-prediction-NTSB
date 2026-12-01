[README_aircraft_accident.md](https://github.com/user-attachments/files/35692435/README_aircraft_accident.md)
# Algorithmic Aircraft Accident Analysis Using Machine Learning for Predictive Risk Management
Temporally validated ML benchmark on 17,089 NTSB accident records (2015–2025), with an interpretable RiskScore and a human-in-the-loop risk management framework.

![Python](https://img.shields.io/badge/python-3.x-blue)
![Models](https://img.shields.io/badge/models-Gradient%20Boosting%20%7C%20Random%20Forest%20%7C%20Extra%20Trees%20%7C%20MLP-orange)
![Data](https://img.shields.io/badge/data-NTSB%202015--2025-lightgrey)
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11647928-00629B)](https://ieeexplore.ieee.org/abstract/document/11647928)
![License](https://img.shields.io/badge/license-MIT-green)

> A temporally validated, leakage-controlled machine learning benchmark on 17,089 NTSB aviation accident records (2015–2025), combined with an interpretable RiskScore and a human-in-the-loop decision-support framework for aviation safety management.

**Published paper:** [Algorithmic Aircraft Accident Analysis Using Machine Learning Models for Predictive Risk Management](https://ieeexplore.ieee.org/abstract/document/11647928) (IEEE Xplore)

> **Scope note.** This is a proof-of-concept for risk stratification and screening using historical records. It is **not** a system that independently predicts future accidents in real time. See [Limitations](#limitations).

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [AI-PRMS: Proactive Risk Management Framework](#ai-prms-proactive-risk-management-framework)
- [Conclusion](#conclusion)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Aviation safety has traditionally been reactive: accidents are investigated and corrective measures follow. As air traffic grows and operating environments become more complex, safety teams increasingly need data-driven tools that surface risk earlier and can be explained, audited and governed.

**What this project does**

- Builds a **temporally validated, leakage-controlled benchmark** for aviation risk modelling using only pre-event and at-event variables (temporal, geographic, aircraft, operational, environmental).
- Evaluates four conventional ML models on three related tasks:
  1. **Multiclass accident severity prediction** (Minor / Serious / Fatal / Unknown)
  2. **Tri-class risk stratification** (Low / Medium / High)
  3. **Binary high-risk alerting** (High vs. Non-High)
- Introduces an **interpretable RiskScore**, a transparent weighted score built from pre-flight variables.
- Proposes **AI-PRMS**, a four-stage decision-support architecture with governed thresholds, human-in-the-loop review and continuous monitoring.

**What it is not.** The main contribution is not a new model architecture. It is a controlled evaluation of how far standard tabular ML can go when trained only on pre-event variables, plus a transparent baseline for future prospective work.

**Who it is for.** Aviation safety analysts, safety management system (SMS) teams, regulators, and researchers working on explainable and governable AI in safety-critical settings.

**Tech stack.** Python, scikit-learn, pandas, NumPy, Matplotlib, with geospatial mapping built on OpenStreetMap and CARTO tiles.

<img width="521" height="269" alt="Picture1" src="https://github.com/user-attachments/assets/60b2481b-5f11-4eec-af65-81806b1021c1" />

*Geospatial distribution of aviation accidents in the dataset.*

---

## Objectives

**Research questions**

1. What key risk factors, patterns and trends contribute to aviation incidents, based on aircraft accident data from 2015 to 2025?
2. How effective are AI-based predictive models at identifying risk patterns and forecasting the likelihood of aircraft accidents from historical data?
3. Can machine-learning-assisted insights support proactive risk mitigation in air traffic flow management?
4. Can an AI-driven predictive framework be developed to enhance proactive aircraft accident risk management?

**Contributions**

- A transparent, temporally validated benchmark for severity prediction from pre-event variables.
- An interpretable RiskScore with tri-class and binary alerting formulations.
- A governance-oriented framework covering drift monitoring, threshold review, calibration and audit trails.

---

## Data Sources

| Item | Details |
|---|---|
| **Source** | [NTSB Aviation Accident Database](https://data.ntsb.gov/carol-main-public/basic-search) |
| **Period** | 2015–2025 |
| **Size** | 17,089 records × 32 columns |
| **Accessed** | 6 August 2025 |
| **Map tiles** | OpenStreetMap contributors, CARTO |

**Input features** (pre-event and at-event only)

| Category | Examples |
|---|---|
| Temporal | `Year`, `Month`, `DayOfWeek`, `Hour`, derived `NightTime` |
| Geographic | `Latitude`, `Longitude`, `AirportID`, `City`, `Country` |
| Aircraft / technical | `Make`, `Model`, `ModelYear`, `AircraftCategory`, `NumberOfEngines`, `AmateurBuilt`, derived `AircraftAge` (capped at 50 years) |
| Operational | `FAR`, `Scheduled`, `PurposeOfFlight` |
| Environmental | `WeatherCondition` (e.g. VMC / IMC / Unknown) |

**Removed to prevent leakage.** Outcome and investigation-derived fields: `HighestInjuryLevel`, fatal / serious / minor injury counts, `TotalInjuries`, damage and destruction indicators, probable cause, narrative / analysis text, and final-report or enforcement outcomes.

**Cleaning and preprocessing**

- Robust numeric parsing using pattern-based text removal and type-forcing conversion.
- Median imputation for numeric features and an `"Unknown"` label for categoricals.
- Fuzzy matching and regular expressions to resolve inconsistent categories (e.g. `WeatherCondition`).
- One-hot encoding with `handle_unknown='ignore'`. Sparse matrices are used for tree models and dense tensors for the MLP.

**Data limitations.** Several human and organisational risk factors are poorly represented in accident records, and changes in data collection and reporting over time can affect results.

---

## Methodology

### 1. Temporal protocol

A chronological split replaces random shuffling, so future accidents never appear in training.

| Partition | Period |
|---|---|
| Training | 2015–2022 |
| Test (held out, used once) | 2023–2025 |

Model selection and tuning use time-aware validation inside the training period only.

### 2. Models

Random Forest (RF), Gradient Boosting (GB), Extra Trees (ET) and Multi-layer Perceptron (MLP), all behind one unified preprocessing pipeline.

### 3. Class imbalance

Inverse-frequency class weights are applied during training using a weighted cross-entropy objective:

$$
\mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} w_{y_i}\sum_{k} \mathbb{1}\{y_i = k\}\,\log \hat{p}_{ik}, \qquad w_{y_i} = \frac{1}{n_{y_i}}
$$

### 4. The three tasks

| Task | Target | Purpose |
|---|---|---|
| **1. Multiclass severity** | Minor / Serious / Fatal / Unknown | Realistic benchmark of prediction from historical records |
| **2. Tri-class risk stratification** | Low / Medium / High | Interpretable risk tiers from the RiskScore |
| **3. Binary high-risk alerting** | High vs. Non-High | Operational screening with governed thresholds |

### 5. RiskScore

A weighted sum of normalised, interpretable pre-flight components:

$$
\text{RiskScore}_i = w_{\text{Age}}\,\text{AgeNorm}_i + w_{\text{Weather}}\,\text{WeatherSeverity}_i + w_{\text{Night}}\,\text{NightTime}_i + w_{\text{Purpose}}\,\text{PurposeRisk}_i
$$

| Component | Definition |
|---|---|
| `AgeNorm` | Normalised aircraft age, capped at 50 years |
| `WeatherSeverity` | IMC = 1.0, Unknown = 0.5, VMC = 0.0 |
| `NightTime` | 1 if `Hour ≥ 18` or `Hour < 6`, else 0 |
| `PurposeRisk` | Hazard index estimated from the training data: probability of a Serious or Fatal outcome by purpose of flight |
| Weights | Derived from permutation importance and projected onto a probability simplex so they are non-negative and sum to 1 |

$$
w_j = \frac{\max(0,\tilde{w}_j)}{\sum_m \max(0,\tilde{w}_m)}, \qquad \sum_j w_j = 1
$$

**Risk classes** use training-set quantiles:

| Class | Rule |
|---|---|
| Low | score < τ<sub>0.50</sub> |
| Medium | τ<sub>0.50</sub> ≤ score < τ<sub>0.90</sub> |
| High | score ≥ τ<sub>0.90</sub> |

### 6. Alerting, calibration and monitoring

- **Alert rule:** $\hat{A}_i(\theta) = \mathbb{1}\{\hat{p}_i(\text{High}) \ge \theta\}$
- **Threshold tuning:** maximise a recall-favouring $F_\beta$ (β > 1) or Youden's J on the training / validation window.
- **Calibration:** optional Platt or isotonic calibration, tracked with the Brier score.
- **Drift:** monitored with the Population Stability Index (PSI) to trigger threshold review or retraining.

### 7. Explainability

Model-agnostic **permutation importance** on the temporal test set identifies stable predictors of severity.

---

## Evaluation Metrics

| Metric | Why it is used |
|---|---|
| **Accuracy** | Overall correctness (dominated by the majority Minor class in Task 1) |
| **Macro-F1** | Class-balanced performance, the headline metric for the severity task |
| **Weighted-F1** | F1 weighted by class prevalence |
| **Macro ROC-AUC (One-vs-Rest)** | Threshold-independent discrimination across classes |
| **Precision / Recall (macro and binary)** | Trade-off between false alarms and missed high-risk events |
| **Brier score, PSI** | Calibration reliability and drift monitoring (governance) |

All results are on the 2023–2025 temporal hold-out.

---

## Results

### Task 1: Multiclass accident severity

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro ROC-AUC |
|---|---|---|---|---|
| **Gradient Boosting** | 0.4305 | **0.3836** | 0.4527 | **0.6607** |
| Extra Trees | 0.5471 | 0.3433 | 0.4901 | 0.6402 |
| Random Forest | 0.5552 | 0.3424 | 0.4922 | 0.6511 |
| MLP | 0.4307 | 0.3337 | 0.4365 | 0.5904 |

Gradient Boosting gives the best class-balanced performance. RF and ET reach higher accuracy and Weighted-F1 mainly by favouring the majority Minor class. The modest scores reflect how hard it is to infer fine-grained severity from pre-event variables alone.

### Task 2: Tri-class risk stratification (Low / Medium / High)

| Model | Accuracy | Macro-F1 | Weighted-F1 | Macro Precision |
|---|---|---|---|---|
| **Gradient Boosting** | **0.9849** | **0.9649** | 0.9853 | 0.9485 |
| MLP | 0.9781 | 0.9510 | 0.9776 | 0.9748 |
| Extra Trees | 0.9614 | 0.9150 | 0.9601 | 0.9440 |
| Random Forest | 0.9568 | 0.9045 | 0.9550 | 0.9427 |

### Task 3: Binary high-risk alerting (High vs. Non-High)

| Model | Accuracy | F1 | Precision | Recall |
|---|---|---|---|---|
| **Gradient Boosting** | 0.9843 | **0.9085** | 0.8348 | **0.9965** |
| MLP | 0.9800 | 0.8598 | 0.9498 | 0.7855 |
| Extra Trees | 0.9671 | 0.7336 | 0.9941 | 0.5813 |
| Random Forest | 0.9552 | 0.5971 | 1.0000 | 0.4256 |

**Choosing a model for alerting**

- **Gradient Boosting:** use when the priority is capturing as many high-risk cases as possible (recall 0.9965), accepting some false alarms.
- **Random Forest:** use when false positives must be minimised (precision 1.0000 on the test set), accepting that many high-risk cases are missed (recall 0.4256).
- **MLP / Extra Trees:** intermediate trade-offs.

> **How to read Tasks 2 and 3.** The RiskScore labels are produced by a fixed, quantile-based rule applied to a small subset of the same pre-event inputs the models see. The high scores show that the models can learn that transparent rule with high fidelity. They are **not** evidence of independent prediction of future accidents, and they are not directly comparable with Task 1.

---

## Key Insights

### Patterns in the accident data

1. **Summer peak.** Accidents are most frequent in summer, with July the highest (2,119) and December the lowest (998).
2. **Regional concentration.** The South US has the most accidents (4,782), followed by the West (4,169).
3. **Alaska stands out on rate.** Alaska has the highest accident rate among US regions at 121.51 per 100,000 population, more than 60 times the Northeast (1.89). Remote, mountainous and weather-prone operating environments act as risk intensifiers.
4. **Most accidents happen in good weather.** About 73.6% occur under Visual Meteorological Conditions (VMC), pointing to pilot error, mechanical failure and procedural lapses rather than weather alone.
5. **IMC is rarer but more severe.** Instrument Meteorological Conditions are less frequent yet are associated with higher average severity.

<img width="513" height="352" alt="Picture2" src="https://github.com/user-attachments/assets/cfb9612e-208c-4311-a728-a1bbdf963ea0" />
<img width="813" height="576" alt="image" src="https://github.com/user-attachments/assets/eeca0518-d241-4112-9209-af563d09c8f6" />
<img width="654" height="476" alt="image" src="https://github.com/user-attachments/assets/2c1b2248-7ee1-4e7e-bb10-d9d78e2accf6" />

### Model findings

6. **Severity is hard to predict from pre-event data.** The best Macro-F1 is 0.3836 and Macro ROC-AUC is about 0.66, and the paper presents this as an honest benchmark rather than a weakness.
7. **Top predictors.** Permutation importance ranks `WeatherCondition` first, followed by `AirportID`, `Country`, `AircraftCategory` and `Make`. This matches domain knowledge that environment, operating setting and aircraft class shape accident outcomes.
8. **Different tasks suit different models.** Gradient Boosting is best for class-balanced severity and recall-first alerting, while Random Forest suits precision-first alerting.

<img width="1116" height="570" alt="Permutation importance" src="https://github.com/user-attachments/assets/44418b74-d4c7-4819-a95b-ab671411f16b" />

---

## AI-PRMS: Proactive Risk Management Framework

AI-PRMS turns model outputs into early-mitigation signals through governed thresholds, human-in-the-loop (HIL) review and continuous monitoring.

<img width="747" height="725" alt="image" src="https://github.com/user-attachments/assets/7f18c0ef-fa18-4199-b5d7-ab0384939203" />


| Stage | What happens |
|---|---|
| **1. Data ingestion and preprocessing** | Automated pipelines bring in aircraft, weather, flight, timing and geography data with schema validation, robust parsing, imputation and encoding |
| **2. AI modelling and scoring** | Task 1 severity, Task 2 RiskScore and tri-class tiers, Task 3 thresholded binary alerts |
| **3. Decision support** | Severity probabilities, risk classes and alerts feed prioritised triage, escalation rules and operator dashboards with top-feature explanations |
| **4. Continuous learning and monitoring** | Outcomes and incident reports drive recalibration, threshold review and retraining on rolling windows. HIL approvals and overrides are logged |

**Governance elements**

- **Monitoring:** continuous tracking of data and concept drift and calibration reliability.
- **Threshold governance:** regular review of decision boundaries.
- **Auditability:** logged decisions with periodic back-testing.

**Intended uses in air traffic management:** flag elevated-risk operations, inform route and timing adjustments that reduce hazardous exposure, and prioritise targeted inspections for ageing aircraft operating in adverse conditions.

---

## Conclusion

**Summary.** Historical accident data can support a useful, interpretable benchmark for aviation risk analysis. Machine-learning models can help organise historical risk information and support human decision-making. The study does **not** show that they can independently prevent incidents in real time. The proposed framework links ML outputs to operational safety workflows in an explainable and governable way, supporting a shift from reactive investigation to proactive safety management.

### Limitations

- The work relies exclusively on historical accident records and pre-event characteristics, so it is a proof of concept rather than a live predictive system.
- The strongest tri-class and binary results are partly explained by the RiskScore and alert labels being derived from pre-event variables closely related to the model inputs.
- External validity is low: results may not transfer to other regions, systems or situations.
- Even with a temporal split, uneven class sizes and changes in data collection and reporting can bias evaluation and hide performance on smaller classes.
- Design choices (imputation, one-hot encoding, quantile thresholds) influence RiskScore calibration and model behaviour.

### Recommendations and future work

- Run stakeholder evaluation in **shadow mode** before any operational use, with HIL review and documented governance.
- Improve risk-score computation and incident-record quality through data-quality checks, probability calibration and threshold tuning aligned with safety objectives.
- Build well-documented prototype APIs and user-centred interfaces, with explanations and audit trails.
- Carry out controlled trials with stakeholders, fairness and bias assessments, and policy and legal reviews.

---

## Repository Structure

> Suggested layout. Adjust to match your repository.

```
<repo-name>/
├── data/
│   ├── raw/              # NTSB export (check the NTSB terms before committing)
│   └── processed/        # Cleaned, leakage-controlled feature table
├── notebooks/            # EDA, modelling, RiskScore and permutation importance
├── src/                  # Preprocessing, RiskScore, training, evaluation
├── images/               # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you use this work, please cite the paper:

```
J. O. Ogunlola, O. A. Ojo, O. V. Omolade, O. S. Ekejiuba, B. A. Abiola, and
B. S. Alfred, "Algorithmic Aircraft Accident Analysis Using Machine Learning
Models for Predictive Risk Management," 2026 International Conference on Cybersecurity, Digital Forensics, and AI Applications (ICCSDFAI), 2026.
[Online]. Available: https://ieeexplore.ieee.org/abstract/document/11647928
```

```bibtex
@inproceedings{ogunlola_aircraft_accident_ml,
  author    = {Ogunlola, John Olalere and Ojo, Olayinka Anthony and Omolade, Opeyemi Victor and Ekejiuba, Ogechi Smart and Abiola, Babatunde Alexander and Alfred, Bartholomew Sunday},
  title     = {{Algorithmic Aircraft Accident Analysis Using Machine Learning Models for Predictive Risk Management}},
  booktitle = {[Conference name]},
  year      = {[Year]},
  doi       = {[DOI]},
  url       = {https://ieeexplore.ieee.org/abstract/document/11647928}
}
```

---

## Authors

University of Greater Manchester, Bolton / Manchester, United Kingdom.

| Author | Unit | ORCID |
|---|---|---|
| John Olalere Ogunlola | Research and Doctoral College | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Olayinka Anthony Ojo | Computing Department | [0000-0003-3209-549X](https://orcid.org/0000-0003-3209-549X) |
| Opeyemi Victor Omolade | MRes Artificial Intelligence | [0009-0007-6034-0778](https://orcid.org/0009-0007-6034-0778)|
| Ogechi Smart Ekejiuba | Research and Doctoral College | [0009-0005-4520-8379](https://orcid.org/0009-0005-4520-8379) |
| Babatunde Alexander Abiola | Research and Doctoral College | [0009-0004-8193-440X](https://orcid.org/0009-0004-8193-440X) |
| Bartholomew Sunday Alfred | Research and Doctoral College | [0009-0008-1611-5247](https://orcid.org/0009-0008-1611-5247) |

**Contact:** open an issue on this repository, or email the lead author at johnogunlola@ieee.org.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details. The underlying NTSB data is public but subject to the NTSB's own terms of use.

---

## Acknowledgements

- National Transportation Safety Board (NTSB) for the Aviation Accident Database.
- OpenStreetMap contributors and CARTO for map tiles.
- The scikit-learn, pandas and Matplotlib communities.
- Research and Doctoral College, University of Greater Manchester.

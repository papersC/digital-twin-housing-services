# S-ABDT: An Agentic AI and Blockchain-Enabled Digital Twin Framework for Public Housing Services with Citizen Sentiment-Driven Demand Modelling

[![Target Venue](https://img.shields.io/badge/Target%20Journal-IEEE%20Internet%20of%20Things%20Journal%20(Q1)-00629B)](https://ieee-iotj.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)

**Author:** Dr. Khaled Adnan Almiani — Department of Computer Information Science, Higher Colleges of Technology, Fujairah, UAE.

---

## Overview

This repository provides the complete, reproducible research artifact and Overleaf-ready LaTeX manuscript for the **Sentiment-Informed Agentic Blockchain Digital Twin (S-ABDT)** framework for public housing services.

S-ABDT unifies three core capabilities over an end-to-end five-stage public housing service pipeline (*Intake $\rightarrow$ Verification $\rightarrow$ Review $\rightarrow$ Approval $\rightarrow$ Allocation/Payment*):

1. **Citizen Sentiment-Driven Demand Modelling (`src/sentiment_demand.py`)**: Extracts daily satisfaction ($s_t$), urgency ($u_t$), and policy-expectation ($e_t$) indices from multi-channel citizen interactions as leading indicators of non-stationary application surges.
2. **Multi-Agent Digital Twin Orchestration (`src/digital_twin.py`, `src/agents.py`)**: Coordinates five specialized agents (Sentiment Analysis, Demand Forecasting, Process-Capacity Optimization, Counterfactual Policy Simulation, and Crisis Response) in a closed-loop *Sense–Simulate–Decide–Anchor* cycle.
3. **Permissioned Blockchain Provenance & Smart Contract Governance (`src/blockchain_provenance.py`, `contracts/HousingTwinProvenance.sol`)**: Anchors 6-hour SHA-256 Merkle state roots, versioned AI model hashes, counterfactual simulation proofs, and $k$-of-$n$ inter-agency approvals across a 4-node consortium (Housing Authority, Ministry of Finance, Municipal Land Registry, Independent Audit Office).

> **Integrity & Data Note:** All quantitative experiments use a controlled, reproducible **synthetic benchmark** (`scripts/sim_digital_twin_housing.py`); no live or proprietary government citizen records are included or claimed.

---

## Repository Structure

```text
digital-twin-housing-services/
├── README.md
├── requirements.txt
├── .gitignore
├── cover_letter.md                    # Tailored submission cover letter for IEEE IoTJ
├── src/
│   ├── __init__.py
│   ├── sentiment_demand.py            # Sentiment signal generator & augmented demand model
│   ├── digital_twin.py                # Formal 5-stage public housing state-space twin
│   ├── agents.py                      # 5-agent closed-loop orchestration engine
│   └── blockchain_provenance.py       # IBFT 2.0/Raft Merkle anchoring & batching simulator
├── contracts/
│   └── HousingTwinProvenance.sol      # Permissioned EVM smart contract (Solidity ^0.8.20)
├── scripts/
│   └── sim_digital_twin_housing.py    # 30-seed x 180-day benchmark & figure generator
├── figures/                           # Generated publication-grade figures (PDF & 300-DPI PNG)
├── results/                           # Generated CSV & JSON benchmark result tables
└── paper/
    ├── main.tex                       # Self-contained IEEEtran Q1 manuscript
    ├── references.bib                 # 30 verified peer-reviewed DOI references
    ├── figures/                       # Self-contained figures for direct Overleaf upload
    ├── main.pdf                       # Compiled publication-ready PDF
    └── overleaf-bundle.zip            # Direct-upload Overleaf archive
```

---

## Reproducing All Experiments, Tables, and Figures

```bash
pip install -r requirements.txt
python3 scripts/sim_digital_twin_housing.py
```

Running this script executes 30 Monte Carlo replications $\times$ 180 simulated days across three scenarios (**S1: Eligibility Shift**, **S2: Budget Reallocation**, **S3: Compound Crisis**) and four architectures (**Static-HF**, **DT-Base**, **Agentic-DT (No BC)**, **Proposed S-ABDT**), regenerating all CSV/JSON tables in `results/` and all four figures in `figures/` and `paper/figures/`.

### Key Benchmark Findings (30 Seeds $\times$ 180 Days)

| Architecture | Avg. MAPE (%) | Mean Backlog | Mean SLA Breach (%) | S3 Crisis Lead (Days) | Tamper Detection (%) |
|---|---:|---:|---:|---:|---:|
| Static-HF | 16.28 | 606.83 | 8.62 | $-18.00$ | 0.0 |
| DT-Base (No Sentiment) | 11.48 | 403.95 | 0.90 | $-14.47$ | 0.0 |
| Agentic-DT (No BC) | 8.47 | 117.69 | 0.0002 | $+1.97$ | 0.0 |
| **Proposed S-ABDT** | **8.47** | **117.69** | **0.0002** | **$+1.97$** | **100.0** |

- **Blockchain 6-Hour Merkle Batching:** 198.11 ms mean commit latency (219.03 ms P95), 8,480 effective events/sec, 1.12 KB/day on-chain footprint (**99.97% storage reduction** vs. raw off-chain telemetry).

---

## Compiling the Paper / Uploading to Overleaf

- **Overleaf:** Upload `paper/overleaf-bundle.zip` directly to Overleaf (`New Project -> Upload Project`). It compiles cleanly with `pdfLaTeX` + `BibTeX` using standard `IEEEtran`.
- **Local LaTeX:**
  ```bash
  cd paper
  pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
  ```

---

## Citation

```bibtex
@article{almiani2026sabdt,
  author  = {Khaled Adnan Almiani},
  title   = {An Agentic AI and Blockchain-Enabled Digital Twin Framework for Public Housing Services with Citizen Sentiment-Driven Demand Modelling},
  journal = {IEEE Internet of Things Journal (Submitted)},
  year    = {2026}
}
```

## License

Released under the MIT License for academic reproducibility.

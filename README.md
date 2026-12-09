<div align="center">

# From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues

<p>
  <a href="https://arxiv.org/abs/2612.12663"><img src="https://img.shields.io/badge/arXiv-2612.12663-b31b1b.svg" alt="arXiv:2612.12663"></a>
  <img src="https://img.shields.io/badge/AAAI%202027-Accepted-1e4e79.svg" alt="AAAI 2027">
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Code%20License-MIT-green.svg" alt="Code License: MIT"></a>
  <img src="https://img.shields.io/badge/Inpatient%20PSG%20Data-No%20Redistribution-orange.svg" alt="Inpatient PSG Data: No Redistribution">
</p>

Official repository for the AAAI 2027 paper *"From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues"* ([Extended Version on arXiv](https://arxiv.org/abs/2612.12663)).

</div>

---

## Repository Structure

```text
dissent-audit-priority/
├── auditlog_l2/                        # Core tie-aware metrics (AUROC, Capture) and reader sampling
│   ├── __init__.py
│   └── core.py
├── scripts/                            # Preprocessing adapters for public retrospective benchmarks
│   ├── prepare_primary_data.py         # Reverberi (2022) and Fogliato (2021)
│   └── prepare_collab_cxr.py           # Collab-CXR (2025)
├── experiments/                        # Main evaluation scripts
│   ├── run_retrospective_l2.py         # Five retrospective benchmarks (L1/L2 inference)
│   ├── run_policy_sensitivity.py       # Four fixed prioritization policies
│   └── run_inpatient_psg.py            # Inpatient PSG two-stage bootstrap evaluation
├── data/
│   └── inpatient_psg/                  # Deidentified inpatient PSG score tables (no redistribution)
│       ├── cases.csv                   # case_id, ai_error, ai_risk
│       ├── traces.csv                  # case_id, reader_id, trace_flag
│       └── clusters.csv                # case_id, record_id
├── requirements.txt
└── LICENSE
```

---

## Installation

CPU only, Python 3.11+, requiring only `numpy` and `pandas`:

```bash
git clone https://github.com/yudaleng/dissent-audit-priority.git
cd dissent-audit-priority

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Quick Start

### 1. Inpatient PSG Evaluation

Run directly using the deidentified derived score tables in `data/inpatient_psg/`:

```bash
# Fast smoke check (200 two-stage bootstrap replicates, ~2s)
python experiments/run_inpatient_psg.py --smoke

# Formal reported run (10,000 replicates)
python experiments/run_inpatient_psg.py
```

Outputs are written to `outputs/inpatient_psg/RESULTS.csv`.

### 2. Retrospective Public Benchmarks

Obtain the three upstream public datasets directly from their official source publications and accompanying official data repositories (under each dataset's upstream license and terms of use), and place the raw files at the expected local paths below:

| Benchmark | Official Source Publication | Expected Local File Path |
| :--- | :--- | :--- |
| **Reverberi** | Reverberi et al. (2022), *Scientific Reports*, 12(1): 14952 | `data/raw/reverberi/dataset.csv` |
| **Fogliato** | Fogliato, Chouldechova, and Lipton (2021), *Proc. ACM Hum.-Comput. Interact.*, 5(CSCW2): 428 | `data/raw/fogliato/Predictions.csv` |
| **Collab-CXR** | Moehring et al. (2025), *Scientific Data*, 12(1): 739 | `data/raw/collab_cxr/data_public.txt.gz` |

Preprocess into canonical `cases.csv` and `traces.csv` tables under `data/retrospective/`:

```bash
python scripts/prepare_primary_data.py
python scripts/prepare_collab_cxr.py
```

Run the primary retrospective evaluations (add `--smoke` for quick mechanical checks):

```bash
# L1/L2 reader-aware inference across all 5 retrospective settings
python experiments/run_retrospective_l2.py --jobs 3

# Four fixed prioritization policies (fixed-additive, risk-first, dissent-first, equal-rank)
python experiments/run_policy_sensitivity.py
```

---

## Inpatient PSG Dataset & Data Use Terms

The dataset under `data/inpatient_psg/` contains **164,779** deidentified 30-second sleep-staging epochs from **169** inpatient PSG records scored by **21** pseudonymized sleep technicians:

| File | Columns | Description |
| :--- | :--- | :--- |
| `cases.csv` | `case_id, ai_error, ai_risk` | Binary AI error vs. independent reference and routing-time risk score |
| `traces.csv` | `case_id, reader_id, trace_flag` | Pseudonymous technician ID and binary post-AI stage-modification indicator |
| `clusters.csv` | `case_id, record_id` | Pseudonymous PSG record cluster ID for two-stage resampling |

- **Privacy boundary:** Raw PSG signals, sleep-stage labels, timestamps, and personal identifiers are excluded. Clinical data collection was approved by the Medical Ethics Committee of the First Affiliated Hospital of the Air Force Medical University (Xijing Hospital; approval No. `KY20232257-C-1`).
- **Non-redistribution restriction:** These deidentified inpatient PSG score tables are provided **solely for non-commercial academic research and reproduction of this paper**. **Redistribution, re-uploading, sublicensing, commercial use, or any attempt to re-identify patients or clinicians is strictly prohibited** without prior written permission from the authors and originating institution.

---

## Citation

If you find this work useful in your research, please cite:

```bibtex
@misc{mei2026aiadviceauditpriority,
      title={From AI Advice to Audit Priority: Evaluating Whether Human Dissent Improves Model-Risk Queues},
      author={Shuhao Mei and Jinyang Li and Yuxuan Wan and Naibo Ji and Ruoxi Yun and Di Zhang and Yihuan Chen and Jinbo Sun},
      year={2026},
      eprint={2612.12663},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2612.12663},
}
```

---

## License

- **Source code:** Original software in this repository (`auditlog_l2/`, `scripts/`, `experiments/`) is licensed under the [MIT License](LICENSE).
- **Inpatient PSG data (`data/inpatient_psg/`):** **Not covered by the MIT License.** Provided for non-commercial academic research and reproducibility only; **no redistribution** without prior written authorization.
- **Third-party public datasets:** Reverberi, Fogliato, and Collab-CXR are not bundled in this repository and remain governed by their respective upstream licenses and terms of use.

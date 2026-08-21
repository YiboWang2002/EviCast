<div align="center">

# EviCast

### Interventional Evidence-State Decomposition for Forecasting Retrieval Value in RAG

**Predict whether a RAG configuration is worth deploying before large-scale execution**

[Method](#method-overview) · [Results](#main-results) · [Quick Start](#quick-start) · [Reproduction](#reproducing-the-paper-experiments) · [Structure](#repository-structure)

</div>

---

## Overview

Retrieval-augmented generation equips large language models with external knowledge that can be updated and traced to its source. Yet being able to retrieve evidence does not guarantee that a generator can benefit from it. For the same task and generator, different retrievers may yield positive, negligible, or even negative utility. Enabling RAG indiscriminately can degrade task performance while continuously increasing retrieval and long-context inference costs. Testing every retriever through complete with- and without-retrieval trials, however, makes the diagnostic cost grow linearly with the number of candidates.

**EviCast** formulates this challenge as deployment-level, amortized retrieval-necessity diagnosis. Given a generator, a task distribution, and a set of candidate retrievers, EviCast forecasts the end-to-end net gain of each retriever over the no-retrieval baseline before large-scale execution, then decides whether to enable RAG or retain the base model.

<p align="center">
  <img src="assets/evicast_motivation.png" width="96%" alt="Motivation of EviCast">
</p>

The figure above captures the central motivation. Even when the task distribution and generator remain fixed, evidence returned by different retrievers can produce sharply different end-to-end utility. A deployment team otherwise faces two unsatisfactory options. Enabling every retriever introduces performance risk and recurring cost, while directly testing each configuration requires `(J+1)n` generation calls. EviCast asks a more fundamental question before deployment: **can the target generator reliably convert the evidence supplied by this retriever into task utility?**

## Method Overview

EviCast decomposes the deployment utility of a candidate retriever into two reusable components:

1. **Generator evidence-state response.** Controlled evidence states are constructed on a shared calibration set to measure how the generator changes relative to its no-retrieval baseline.
2. **Retriever evidence-state distribution.** Each candidate retriever is run offline to estimate how often it produces each evidence state.

The two components are combined through the law of total expectation:

$$
\widehat{\Delta}_j
=\sum_{h\in\mathcal{H}}\widehat{w}_h
\sum_{s\in\mathcal{S}}
\widehat{p}_{j,h,s}\widehat{G}_{g,h,s}.
$$

Here, $\widehat{G}_{g,h,s}$ is the response of generator $g$ under task stratum $h$ and evidence state $s$, while $\widehat{p}_{j,h,s}$ is the probability that retriever $r_j$ produces that state. The generator response profile is measured once. A newly added retriever requires only offline state-distribution estimation and no additional controlled generation.

<p align="center">
  <img src="assets/evicast_framework.png" width="98%" alt="EviCast framework">
</p>

### Two-Gate Deployment Decision

EviCast does not enable retrieval from a point estimate alone. It jointly evaluates two conditions:

$$
\widehat{a}_j
=\mathbf{1}[m_j>\tau],\mathbf{1}[L_j>0].
$$

- **Evidence-separability gate** $m_j>\tau$: the retrieval representation must reliably separate task-relevant evidence from distractors.
- **Utility-confidence gate** $L_j>0$: the 95% confidence lower bound of predicted net utility must be positive.

EviCast enables RAG only when both gates pass. This rule distinguishes two concepts that are often conflated: whether useful evidence can be retrieved and whether the generator can actually use that evidence.

<p align="center">
  <img src="assets/retrieval_decision_plane.png" width="68%" alt="Two-gate deployment decision plane">
</p>

### Topology-Aware Evidence States

In multi-hop question answering, the number of correct passages is not sufficient to characterize utility. For a fixed top-2 retrieval result, EviCast defines three mutually exclusive states:

| State | Evidence composition | Functional role |
|:---:|---|---|
| $N$ | No terminal evidence | Cannot directly provide the final answer |
| $A$ | Terminal evidence with a distractor | Provides answer information but not the complete reasoning chain |
| $AB$ | Terminal evidence with bridge evidence | Covers both answer information and the multi-hop connection |

This representation explicitly models the nonlinear complementarity between terminal and bridge evidence. Although states $N$ and $A$ may each contain one annotated supporting passage, their effects on the generator can differ dramatically.

## Main Results

All experiments follow a shared-calibration, frozen-decision, and independent-test protocol. Every deployment decision is made before the final test outcomes are observed.

| Evaluation scope | Deployment decisions | Utility MAE ↓ | Diagnostic efficiency |
|---|:---:|:---:|---|
| Multiple RAG mechanisms, 10 task configurations | **9/10**, **0 false enables** | — | Rejects configurations without stable utility |
| HotpotQA, 14 retrieval configurations | **14/14** | **2.75%** | 480 → **96** calls, an **80%** reduction |
| MuSiQue and HotpotQA, 2 generators and 4 retrievers | **16/16** | **2.81%** | **20%** fewer calls than Direct |
| MuSiQue, HotpotQA, and 2WikiMultiHopQA | **23/24** | **2.85%** | Generalizes across datasets, generators, and retrievers |

> **Lower MAE is better.** MAE measures the mean absolute difference between forecast F1 gain and independently observed test F1 gain.

### One Calibration, Reused across Retrievers

Across 14 HotpotQA retrieval configurations, EviCast reaches **0.983 Pearson** and **0.890 Spearman** correlation between forecast and independent test gains, with an MAE of **2.75%**. Per-retriever Direct calibration obtains 0.818, 0.332, and 9.59%, respectively. EviCast improves forecast accuracy while reducing generation calls from 480 to 96.

<p align="center">
  <img src="assets/utility_forecast_scatter.png" width="92%" alt="Utility forecast comparison between EviCast and Direct calibration">
</p>

### Why Evidence Topology Matters

Controlled response experiments reveal distinctions that correct-passage counts cannot represent. On MuSiQue, states $N$ and $A$ may each contain one correct passage, yet their F1 gains differ sharply:

| Generator | State $N$ | State $A$ | Difference |
|---|---:|---:|---:|
| Qwen2.5-Omni | 4.55% | 50.95% | **46.40%** |
| Phi-4 | 2.58% | 45.65% | **43.07%** |

Merging all cases with one correct passage into a single state hides this structural difference. The complete EviCast model reduces overall MAE from 8.30% for a linear state model and 3.87% for a count state model to **2.81%**, corresponding to error reductions of **66.1%** and **27.4%**.

<table>
  <tr>
    <td width="50%"><img src="assets/topology_state_response.png" alt="Topology-aware evidence-state responses"></td>
    <td width="50%"><img src="assets/diagnostic_cost_scaling.png" alt="Amortized diagnostic cost"></td>
  </tr>
  <tr>
    <td align="center">Different evidence topologies induce different generator responses</td>
    <td align="center">Shared calibration prevents generation cost from scaling with retriever count</td>
  </tr>
</table>

For $n$ calibration examples, $|\mathcal{S}|$ evidence states, and $J$ candidate retrievers, the generation costs are:

$$
C_{\text{EviCast}}=(|\mathcal{S}|+1)n,
\qquad
C_{\text{Direct}}=(J+1)n.
$$

As the number of candidate retrievers grows, the shared generation cost of EviCast remains constant. Adding a retriever incurs only offline retrieval and state-counting costs.

## Quick Start

### 1. Installation

Install the dataset-independent EviCast core:

```bash
git clone https://github.com/YiboWang2002/EviCast.git
cd EviCast
python -m pip install -e .
```

Install the dependencies for the complete retrieval, inference, and analysis pipeline:

```bash
python -m pip install -e ".[experiments]"
```

Install the test dependency and run the test suite:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

### 2. Run Generic Evidence-State Diagnosis

`evicast-diagnose` accepts a JSON file containing:

- `base_scores`: the no-retrieval score for every calibration example
- `state_scores`: per-example scores under each controlled evidence state
- `retriever_states`: the state produced by a candidate retriever for each example
- `representation_margin`: evidence separability relative to an uninformative baseline
- `strata`: optional task-stratum labels

Example input:

```json
{
  "base_scores": [0.0, 0.5, 1.0],
  "state_scores": {
    "N":  [0.0, 0.5, 1.0],
    "A":  [0.5, 1.0, 1.0],
    "AB": [1.0, 1.0, 1.0]
  },
  "retriever_states": ["N", "A", "AB"],
  "representation_margin": 0.18,
  "strata": ["bridge", "bridge", "comparison"]
}
```

Run the diagnosis:

```bash
evicast-diagnose \
  --input /path/to/calibration_input.json \
  --confidence 0.95 \
  --margin-threshold 0.05
```

The output contains the generator response profile, retriever state distribution, predicted net utility, bootstrap confidence interval, both gate outcomes, and the final deployment decision.

### 3. Run Evidence-Separability Diagnosis Independently

`evicast-amenability` accepts an NPZ file containing `x_train`, `y_train`, `x_test`, and `y_test`:

```bash
evicast-amenability \
  --input /path/to/calibration_features.npz \
  --name task_and_generator
```

This interface computes the evidence-state separability margin with a frozen linear probe and runs permutation and nonlinear validity audits. The final deployment rule uses only the prespecified primary criterion and never retunes its threshold against test outcomes.

## Reproducing the Paper Experiments

### Supported Scope

| Dimension | Current implementation |
|---|---|
| Datasets | HotpotQA, MuSiQue, 2WikiMultiHopQA |
| Generators | Qwen2.5-Omni, Phi-4 Multimodal |
| Retrievers | BGE-M3, BM25, TF-IDF, RRF, and frozen control retrievers |
| Evaluation | Token F1, Exact Match, forecast MAE, Pearson, Spearman, decision agreement |
| Uncertainty | Paired stratified bootstrap and utility confidence lower bounds |

### Frozen Reproduction Protocol

The paper experiments follow this order:

```text
Official dataset
   ↓
Freeze the calibration and independent test sets
   ↓
Construct controlled N / A / AB evidence states
   ↓
Run Base and controlled-state generation arms
   ↓
Estimate the shared response profile and freeze deployment decisions
   ↓
Build the independent-test retrieval cache
   ↓
Run Base and Actual retrieval generation arms
   ↓
Compare against frozen decisions and compute final utility
```

The final-test retrieval cache is built only after deployment decisions are frozen, preventing test information from entering the diagnosis.

### Example: Build the 2WikiMultiHopQA Calibration Experiment

```bash
python -m pipeline.diagnosis.build_evicast_2wiki \
  --stage calibration \
  --source /path/to/2wiki_train.parquet \
  --embedding-model BAAI/bge-m3 \
  --device cuda:0
```

### Example: Run One Generation Arm

```bash
python -m pipeline.inference.run_argusqa_hotpotqa \
  --split calibration \
  --arm base \
  --model /path/to/model_checkpoint \
  --model-label public_model_name \
  --data-path /path/to/frozen_calibration.json \
  --retrieval-cache /path/to/calibration_cache.json \
  --output outputs/predictions/calibration_base.json
```

Model, data, output, and device locations are supplied through command-line arguments and do not depend on personal directories or server configuration. Run `python -m <module> --help` to inspect the complete arguments of any script.

### Experiment Script Index

| Experiment | Data and cache builder | Analysis and freezing |
|---|---|---|
| HotpotQA base calibration | `build_argusqa_hotpotqa.py` | `analyze_argusqa_retriever_reuse.py` |
| HotpotQA cross-retriever reuse | `build_argusqa_retriever_sweep.py` | `analyze_argusqa_retriever_reuse.py` |
| HotpotQA retriever extension | `build_argusqa_retriever_extension.py` | `analyze_argusqa_retriever_extension.py` |
| HotpotQA topology states | `build_argusqa_hotpotqa_v4.py` | `analyze_argusqa_hotpotqa_v4.py` |
| MuSiQue nonlinear states | `build_argusqa_musique.py` | `analyze_argusqa_musique_v3.py` |
| MuSiQue topology states | `build_argusqa_musique_v4.py` | `analyze_argusqa_musique_v4.py` |
| 2WikiMultiHopQA prospective evaluation | `build_evicast_2wiki.py` | `analyze_evicast_2wiki.py` |

Some filenames retain the `argusqa` identifier used by the frozen experiment artifacts. This preserves exact compatibility among builders, inference runners, and analyzers. The paper method and all public interfaces are named **EviCast**.

## Repository Structure

```text
EviCast/
├── assets/                          # Paper figures used by this README
├── pipeline/
│   ├── diagnosis/
│   │   ├── evidence_state.py        # Evidence responses, utility forecasting, and two-gate decisions
│   │   ├── state_cli.py             # Dataset-independent public CLI
│   │   ├── retrieval_amenability.py # Evidence-representation separability diagnosis
│   │   ├── build_*.py               # Frozen dataset and retrieval-cache builders
│   │   └── analyze_*.py             # Decision freezing and independent-test analysis
│   ├── inference/
│   │   ├── run_argusqa_hotpotqa.py  # Qwen inference
│   │   └── run_argusqa_phi4.py      # Phi-4 inference
│   └── public_io.py                 # Portable metadata and path sanitization
├── tests/                           # Core algorithm and release-safety tests
├── tools/
│   └── release_audit.py             # Open-source release audit
├── pyproject.toml
└── README.md
```

## Citation

The official BibTeX entry will be added when the paper becomes publicly available. If you find this repository useful, please cite:

> **EviCast: Interventional Evidence-State Decomposition for Forecasting Retrieval Value in RAG**

---

<div align="center">

**Retrievability is not utility. Diagnose before deployment.**

</div>

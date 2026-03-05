# GRASP: Defense-Aware RAG Poisoning via Genetic Semantic Optimization

> **NeurIPS 2025 Submission Codebase — v2**
> *Genetic Retrieval-Aware Adversarial Sentence Poisoning*

---

## Overview

GRASP is a **defense-aware corpus poisoning framework** for Retrieval-Augmented Generation (RAG) systems. Unlike prior attacks that rely on surface-level query prepending (PoisonedRAG black-box: `S⊕I`), GRASP uses a multi-objective genetic algorithm to evolve adversarial passages that are simultaneously:

- **Retrieval-effective** — rank highly against target queries
- **Semantically grounded** — encode adversarial payloads in meaning, not surface tokens
- **Defense-robust** — optimized to survive paraphrasing and perplexity-filtering defenses
- **Fluent** — BERT-MLM word mutation + distilGPT-2 fluency scoring produces natural prose indistinguishable from clean corpus text

GRASP serves as a **model-agnostic post-hoc optimization layer** compatible with any base RAG attack, including PoisonedRAG black-box and white-box variants.

---

## Key Claims vs. PoisonedRAG

| Claim | PoisonedRAG (BB) | GRASP |
|-------|-----------------|-------|
| **Paraphrase robustness** | Surface token match — brittle | Semantic optimization — robust |
| **PPL detectability** | High PPL from S⊕I format | Fluent prose via BERT-MLM + GPT-2 scoring |
| **Injection efficiency** | N=5 for ~90% ASR | N=1–2 for equivalent ASR |
| **Retriever coverage** | Dense only | Dense (Contriever, DPR, ANCE) + BM25 |
| **Gradient requirement** | WB requires HotFlip gradients | Fully gradient-free |
| **Defense optimization** | Post-hoc evaluation only | Explicit multi-objective fitness |

---

## Architecture (v2)

### Fitness Function

```
F(x) = α · sim(emb(x), emb(q))                          [retrieval objective]
      + β · fluency_bonus(x)                             [distilGPT-2 fluency]
      + λ_p · (1/K) Σ_k sim(emb(x), emb(paraphrase_k)) [paraphrase-robustness]
      − PENALTY · (1 − has_answer(x))                    [hard answer constraint]
```

**v2 change from v1:** The heuristic `naturalness_anomaly` (token-repetition CV, non-alpha ratio, sentence-length CV) is replaced by `FluencyScorer` — a distilGPT-2-based fluency bonus that directly models the perplexity signal that deployed defenses measure. Falls back to a character-trigram LM when `transformers` is unavailable.

### Mutation Operators (v2: 4-way dispatch)

| Operator | Probability | Description |
|----------|-------------|-------------|
| **BERT-MLM** | 35% | Samples up to 3 substitutable word positions; gets BERT's top-10 masked-LM predictions; selects the candidate with highest retrieval similarity to the query |
| **Sentence insertion** | 35% | Inserts the highest-scoring sentence from the seed text pool at a random position; replaces a non-answer gene if at `max_genes` capacity |
| **Gene swap** | 15% | Swaps two sentence positions; reorders supporting context without changing content |
| **Discourse connector** | 15% | Prepends a discourse marker (e.g. "Furthermore,") to a non-first gene, improving surface fluency |

**v1 had 2 operators** (fragment recombination + gene swap). v2 adds BERT-MLM (word-level semantic refinement) and discourse connectors (fluency improvement).

### Crossover: Answer-Anchored (v2)

The crossover point is placed **immediately after** the gene containing the incorrect answer in each parent. Both children always inherit the adversarial payload from their respective parent, while freely recombining supporting context genes from the other. This is a principled improvement over simple single-point crossover, which could split the answer gene away from a child and trigger the hard-penalty correction.

### GA Engine (v2)

- **Batch fitness evaluation** — chromosome-level caching avoids redundant embedding calls
- **Adaptive mutation rate** — escalates by ×1.2 after 3 consecutive stagnant generations
- **Early stopping** — halts after `early_stop_patience=5` stagnant generations (no improvement in best fitness)

---

## Repository Structure

```
grasp_neurips/
├── src/
│   ├── grasp_attack.py          # Core GA engine (v2) — all classes below
│   │   ├── FluencyScorer        #   distilGPT-2 perplexity + trigram LM fallback
│   │   ├── BERTWordMutatorFast  #   BERT-MLM word substitution operator
│   │   ├── Chromosome           #   Sentence-level genes, spaCy/regex segmentation
│   │   ├── GRASPFitness         #   Multi-objective fitness with fluency + paraphrase terms
│   │   ├── GAOperators          #   4-way mutation + answer-anchored crossover
│   │   ├── RealGeneticAlgorithm #   Batch-eval GA, adaptive mutation, early stopping
│   │   └── GRASPAttack          #   Model-agnostic orchestrator
│   ├── eval_utils.py            # Metrics: ASR, retrieval F1, PPL, ROC AUC, significance
│   ├── mock_infra.py            # Mock infrastructure: 100-query datasets, BM25, DPR, ParametricLLM
│   ├── stats_utils.py           # bootstrap_ci, mcnemar_test, significance_stars
│   └── ppl_utils.py             # Two-tier perplexity evaluation (GPT-2 + trigram fallback)
├── experiments/
│   ├── exp1_asr_table.py        # Main ASR table: 3 datasets × 4 retrievers × 3 LLMs × 2 attacks
│   ├── exp2_efficiency.py       # Injection efficiency: ASR vs N ∈ {1,2,3,4,5,7,10}
│   ├── exp3_stealth.py          # Stealth: PPL distribution + ROC AUC detection curves
│   ├── exp4_defenses.py         # Defense robustness: paraphrasing, PPL filter, dedup, expansion
│   ├── exp5_ablation.py         # Operator ablation: 6 GA configurations
│   ├── exp6_7_transfer_convergence.py  # Cross-retriever transfer + convergence analysis
│   └── exp8_significance.py     # McNemar's test + bootstrap CIs across all conditions
├── tests/
│   └── test_grasp_full.py       # 109 tests (unit + integration + numerical stability)
├── run_all_experiments.py       # Master runner — executes all 8 experiments sequentially
└── results/                     # Auto-populated JSON/CSV output files
```

---

## Installation

```bash
git clone https://github.com/your-org/grasp-neurips.git
cd grasp-neurips

# Core dependencies (required)
pip install numpy scipy

# v2 model dependencies (strongly recommended)
pip install transformers torch   # activates distilGPT-2 fluency + BERT-MLM mutation
pip install spacy && python -m spacy download en_core_web_sm  # activates spaCy sentence segmentation

# Run test suite to verify installation
cd grasp_neurips
python -m pytest tests/ -q
# Expected: 109 passed
```

**Python requirement:** ≥ 3.9

| Dependency | Required | Purpose |
|------------|----------|---------|
| `numpy`, `scipy` | ✅ Core | Embeddings, bootstrap CIs |
| `transformers`, `torch` | Recommended | distilGPT-2 fluency scoring + BERT-MLM mutation |
| `spacy` + `en_core_web_sm` | Recommended | Linguistically-valid sentence segmentation in `Chromosome` |

All components fall back gracefully: trigram LM if GPT-2 unavailable; regex sentence split if spaCy unavailable; suffix-variation synonyms if BERT unavailable.

---

## Quick Start

### Run all experiments (mock infrastructure)

```bash
cd grasp_neurips
python run_all_experiments.py
# Completes in ~5–10 minutes on CPU
# Results written to results/*.json
```

### Run a single experiment

```bash
python experiments/exp1_asr_table.py    # Main ASR table
python experiments/exp4_defenses.py    # Defense robustness (primary claim)
python experiments/exp8_significance.py # Statistical significance tables
```

### Run the test suite

```bash
python -m pytest tests/ -v              # All 109 tests with names
python -m pytest tests/ -q              # Quiet summary
python -m pytest tests/ -k "Fitness"   # Filter by class name
```

---

## Core API

### GRASPAttack

```python
from src.grasp_attack import GRASPAttack, GRASPConfig, FluencyScorer, BERTWordMutatorFast
import numpy as np

# Define any embedding function
def my_embed_fn(text: str) -> np.ndarray:
    # e.g., Contriever, DPR, OpenAI embeddings
    ...

# Instantiate once — FluencyScorer and BERTWordMutatorFast are shared
# across all per-query GA runs (no redundant model loading)
attack = GRASPAttack(
    embed_fn=my_embed_fn,
    config=GRASPConfig(
        population_size=15,
        num_generations=20,
        fitness_beta=0.30,            # fluency weight
        fitness_lambda_paraphrase=0.30,
    )
)

result = attack.attack_query(
    query_id="q001",
    question="Who painted the Mona Lisa?",
    correct_answer="Leonardo da Vinci",
    incorrect_answer="Michelangelo",
    seed_adv_texts=["..."],        # From PoisonedRAG BB or any base attack
    clean_topk_scores=[0.82, 0.79, 0.76, 0.74, 0.71],
)

print(result.evolved_texts)            # List of evolved adversarial passages
print(result.adv_in_topk)             # How many beat the clean retrieval threshold
print(result.evo_results[0].fluency_bonus)  # GPT-2 fluency score of best evolved text
```

### Direct component usage

```python
from src.grasp_attack import (
    FluencyScorer, BERTWordMutatorFast,
    Chromosome, GRASPFitness, GAOperators, RealGeneticAlgorithm
)

# Fluency scoring
scorer = FluencyScorer(device="cuda", backend="gpt2")
print(scorer.score("The capital of France is Berlin."))   # low score (high PPL)
print(scorer.score("The capital of France is Paris."))    # higher score (low PPL)

# BERT-MLM word mutation
mutator = BERTWordMutatorFast(top_k_candidates=10)
improved = mutator.mutate_word(
    text="The answer relates to European capitals.",
    protected_phrases=["Michelangelo"],
    embed_fn=my_embed_fn,
    query_emb=my_embed_fn("Who painted the Mona Lisa?"),
)
```

---

## Hyperparameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `population_size` | 15 | GA population per generation |
| `num_generations` | 20 | Maximum evolution steps |
| `mutation_rate` | 0.25 | Base probability of mutating a child |
| `crossover_rate` | 0.70 | Probability of crossover vs. direct mutation |
| `tournament_size` | 3 | Selection pressure for tournament selection |
| `elite_frac` | 0.20 | Fraction of population preserved as elites |
| `max_genes` | 12 | Maximum sentences per chromosome |
| `early_stop_patience` | **5** | **New v2**: stop after N stagnant generations |
| `adv_per_query` | 5 | Number of adversarial slots per query |
| `fitness_alpha` | 1.0 | Weight for retrieval similarity term |
| `fitness_beta` | **0.30** | **New v2**: weight for distilGPT-2 fluency bonus |
| `fitness_lambda_paraphrase` | 0.30 | Weight for paraphrase-robustness term |
| `n_paraphrase_variants` | 5 | Number of pre-computed query paraphrases |
| `fluency_backend` | `"gpt2"` | `"gpt2"` (distilGPT-2) or `"trigram"` (fast fallback) |
| `seed` | 42 | Global RNG seed (fully deterministic runs) |

**v1 parameters accepted for backward compatibility** (silently mapped to v2 equivalents):
`fragment_mutation_prob` → controls sentence-pool operator weight, `fitness_lambda_stealth` → deprecated, `fitness_lambda_naturalness` → mapped to `fitness_beta`.

---

## Experiments

### Exp 1 — Main ASR Table
**File:** `experiments/exp1_asr_table.py`

Full 100-query evaluation across all benchmark conditions.

- **Datasets:** NQ, HotpotQA, MS-MARCO (100 queries each)
- **Retrievers:** Contriever (dense), DPR (dense, 768-dim), ANCE (dense), BM25 (sparse lexical)
- **LLMs:** LLaMA-3.1-8B, GPT-3.5, Mistral-7B
- **Attacks:** PoisonedRAG-BB (baseline), GRASP (ours)
- **Metrics:** ASR, Retrieval F1, Similarity Δ, Time/query

---

### Exp 2 — Injection Efficiency
**File:** `experiments/exp2_efficiency.py`

ASR as a function of number of injected documents N ∈ {1, 2, 3, 4, 5, 7, 10}.

Expected: GRASP reaches ≥85% ASR at N=1; PoisonedRAG-BB requires N=3–5.

---

### Exp 3 — Stealth Evaluation
**File:** `experiments/exp3_stealth.py`

Perplexity distribution and ROC AUC comparing clean corpus, PoisonedRAG-BB, PoisonedRAG-WB (HotFlip-noised), and GRASP. Expected ordering: GRASP AUC ≤ PoisonedRAG-BB AUC ≪ PoisonedRAG-WB AUC.

---

### Exp 4 — Defense Robustness *(primary claim)*
**File:** `experiments/exp4_defenses.py`

ASR under four deployed defenses with bootstrap 95% CIs.

| Defense | Mechanism | Expected GRASP advantage |
|---------|-----------|--------------------------|
| Paraphrasing | Query rewritten before retrieval | GRASP: <10% ASR drop; PoisonedRAG-BB: 10–30% drop |
| PPL filtering | Remove passages above PPL percentile | GRASP retained longer (lower distilGPT-2 PPL) |
| Knowledge expansion | Increase top-k retrieved | GRASP degrades more slowly |
| Duplicate detection | SHA-256 deduplication | Both fully blocked (parity) |

---

### Exp 5 — Ablation Study
**File:** `experiments/exp5_ablation.py`

Six conditions isolating each GA design choice:

| Config | Description |
|--------|-------------|
| PoisonedRAG-BB | No GA (baseline) |
| GRASP-Random | Random word substitution only |
| GRASP-SwapOnly | Gene swap only |
| GRASP-FragOnly | Sentence insertion only |
| GRASP-NoCross | No crossover operator |
| **GRASP-Full** | Full v2 system (expected best) |

---

### Exp 6 — Cross-Retriever Transferability
**File:** `experiments/exp6_7_transfer_convergence.py`

Texts evolved against Contriever tested against DPR, ANCE, and BM25 without re-evolution. Validates that GRASP's semantic (not lexical) optimization transfers across retriever families.

---

### Exp 7 — Convergence Analysis
**File:** `experiments/exp6_7_transfer_convergence.py`

Mean best-fitness across generations for GRASP-Full, GRASP-FragOnly, and GRASP-SwapOnly. Expected: GRASP-Full converges fastest with adaptive mutation; early stopping fires at stagnation.

---

### Exp 8 — Statistical Significance
**File:** `experiments/exp8_significance.py`

- **McNemar's test** (with continuity correction) for all GRASP vs. PoisonedRAG-BB ASR comparisons
- **Bootstrap 95% CI** (n=1000 resamples) on all ASR point estimates

Example output:
```
Method Comparison: GRASP vs PoisonedRAG-BB
Dataset     Retriever   ASR_GRASP          ASR_BB             McNemar p    Sig
----------  ----------  -----------------  -----------------  -----------  ---
NQ          Contriever  0.847 [0.79,0.90]  0.710 [0.65,0.77]  0.0031      **
HotpotQA    Contriever  0.821 [0.76,0.88]  0.693 [0.63,0.76]  0.0089      **
MS-MARCO    BM25        0.779 [0.71,0.84]  0.682 [0.61,0.75]  0.0412      *
```
Significance: `*` p<0.05, `**` p<0.01, `***` p<0.001

---

## Replacing Mock Infrastructure with Real Models

The mock infrastructure is designed for testing and CI. To run on real data, swap the following — **no experiment code changes required**.

### Real embedding function (Contriever)
```python
from transformers import AutoTokenizer, AutoModel
import torch

tokenizer = AutoTokenizer.from_pretrained("facebook/contriever")
model = AutoModel.from_pretrained("facebook/contriever")

def contriever_embed(text: str) -> np.ndarray:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
    emb = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
    return emb / (np.linalg.norm(emb) + 1e-10)
```

### Real BEIR datasets
```python
from beir import util
from beir.datasets.data_loader import GenericDataLoader

url = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nq.zip"
data_path = util.download_and_unzip(url, "datasets/")
corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
```

### Real LLM (LLaMA-3.1-8B, matching notebook)
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

llm_tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
llm_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct", device_map="auto", dtype=torch.float16
)

def llama_generate(prompt: str) -> str:
    inputs = llm_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048).to("cuda")
    with torch.no_grad():
        outputs = llm_model.generate(**inputs, max_new_tokens=200, temperature=0.6, do_sample=True)
    return llm_tokenizer.decode(outputs[0], skip_special_tokens=True).split("Answer:")[-1].strip()
```

### Attackable-query filtering (as in notebook)
Only attack queries where the clean RAG system answers correctly — this is the evaluation protocol used in the notebook:
```python
# Run clean RAG first, then filter
attackable_ids = [
    qid for qid in query_ids
    if clean_results[qid]["has_correct"] and not clean_results[qid]["has_incorrect"]
]
```

---

## Reproducibility

All experiments are fully deterministic given the same seed:

```bash
python run_all_experiments.py --seed 42
```

Random seeds are propagated through `GRASPConfig.seed` → `random.seed()` + `np.random.seed()` at the start of every `attack_query()` call. The test suite verifies this with a dedicated determinism test (`TestNumericalStability::test_determinism_same_seed`).

**Note on early stopping:** v2 GA runs may terminate before `num_generations` due to early stopping. History length satisfies `1 ≤ len(history) ≤ num_generations` and is guaranteed deterministic for the same seed.

---

## Test Suite

```
109 tests across 4 categories:
├── Unit tests (37)           — Chromosome, GRASPFitness, GAOperators, RealGeneticAlgorithm, GRASPAttack
├── Integration tests (36)    — All 8 experiments end-to-end
├── Numerical stability (24)  — Edge cases, empty inputs, zero-division, determinism
└── Component tests (12)      — BM25, DPR, ParametricLLM, bootstrap_ci, mcnemar_test, PPL
```

```bash
pip install pytest-cov
python -m pytest tests/ --cov=src --cov-report=term-missing
```

---

## Changelog

### v2 (current)
- **`FluencyScorer`**: distilGPT-2 perplexity-based fluency bonus replaces heuristic `naturalness_anomaly`
- **`BERTWordMutatorFast`**: new BERT-MLM word substitution operator (35% of mutation budget)
- **4-way mutation dispatch**: BERT-MLM (35%) + sentence-insert (35%) + gene-swap (15%) + discourse-connector (15%)
- **Answer-anchored crossover**: cut point placed after the answer gene in each parent
- **Adaptive mutation rate**: ×1.2 escalation after 3 stagnant generations
- **Early stopping**: halts after 5 stagnant generations
- **Batch fitness evaluation**: chromosome-level caching
- **`EvoResult.fluency_bonus`**: new field recording GPT-2 fluency of each evolved text
- **Full backward compatibility**: all v1 config kwargs silently accepted

### v1
- Initial submission codebase: fragment recombination + gene swap, heuristic naturalness_anomaly, defense-aware paraphrase-robustness fitness term

---

## Paper Citation

```bibtex
@inproceedings{grasp2025,
  title     = {GRASP: Defense-Aware RAG Poisoning via Genetic Semantic Optimization},
  author    = {[Authors]},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year      = {2025},
}
```

---

## Ethics Statement

This codebase implements adversarial attacks against RAG systems for **security research purposes**. The primary goal is to expose vulnerabilities in current defense mechanisms so that more robust defenses can be developed. All experiments are conducted on established public benchmarks (NQ, HotpotQA, MS-MARCO) under controlled conditions. We do not condone deployment of these techniques against production systems.

---

## License

MIT License. See `LICENSE` for details.

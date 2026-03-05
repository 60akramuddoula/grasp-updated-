"""
GRASP: Genetic Retrieval-Aware Adversarial Sentence Poisoning
=============================================================
NeurIPS submission — core attack implementation (v2).

Architecture:
  Chromosome           : sentence-level genes with formally enforced answer invariant
                         (spaCy segmentation for linguistically valid sentence boundaries)
  FluencyScorer        : distilGPT-2 perplexity-based fluency bonus; replaces
                         heuristic naturalness_anomaly in fitness
  BERTWordMutatorFast  : BERT-MLM word substitution — retrieval-aware candidate selection
  GRASPFitness         : DEFENSE-AWARE multi-objective fitness
                         F(x) = α·sim(x,q) + β·fluency_bonus(x) − PENALTY·(1−has_answer(x))
                         + λ_p·mean_k sim(x, paraphrase_k)   [paraphrase-robustness]
  GAOperators          : 4-way mutation — BERT-MLM (35%) + sentence-insert (35%)
                         + gene-swap (15%) + discourse-connector (15%)
                         Answer-anchored crossover (cut after the answer gene)
  RealGeneticAlgorithm : Batch-evaluated elitist tournament GA with adaptive mutation
                         and early stopping at 5 stagnant generations
  GRASPAttack          : Model-agnostic orchestrator; works as post-hoc optimizer
                         over ANY base attack's seed texts

Primary novelty claim (defense-aware semantic poisoning):
  The paraphrase-robustness term is the key differentiator from PoisonedRAG-BB,
  which prepends the literal query string (S⊕I) and thus relies on surface-form
  lexical overlap — brittle against paraphrasing defenses.  GRASP instead evolves
  texts that score well across MULTIPLE semantic variants of the query.

  BERT-MLM mutation: word-level semantic optimization that improves retrieval
  similarity while preserving grammatical fluency — producing passages that
  evade perplexity-based defenses which flag incoherent HotFlip-style tokens.

  Answer-anchored crossover: crossover point is placed AFTER the gene containing
  the incorrect answer, guaranteeing both children inherit the adversarial payload
  while freely recombining supporting context genes.
"""

from __future__ import annotations

import logging
import math
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class GRASPConfig:
    """
    Hyperparameters for the GRASP genetic algorithm (v2).
    Backward-compatible: v1 kwargs (fragment_mutation_prob, fitness_lambda_stealth,
    fitness_lambda_naturalness) are accepted and silently mapped to v2 equivalents.
    """
    population_size:        int   = 15
    num_generations:        int   = 20
    mutation_rate:          float = 0.25
    crossover_rate:         float = 0.70
    tournament_size:        int   = 3
    elite_frac:             float = 0.20
    max_genes:              int   = 12
    early_stop_patience:    int   = 5

    adv_per_query:          int   = 5

    # v2 fitness weights
    fitness_alpha:             float = 1.0
    fitness_beta:              float = 0.30  # fluency bonus weight
    fitness_lambda_paraphrase: float = 0.30

    # v1 compat (silently accepted; mapped in __post_init__)
    fitness_lambda_stealth:    float = 0.05
    fitness_lambda_naturalness:float = 0.15
    fragment_mutation_prob:    float = 0.35

    n_paraphrase_variants: int = 5
    fluency_backend: str = "gpt2"
    seed: int = 42

    def __post_init__(self) -> None:
        # Map v1 naturalness weight -> v2 fluency beta if caller set it
        if self.fitness_lambda_naturalness != 0.15:
            self.fitness_beta = self.fitness_lambda_naturalness


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class EvoResult:
    """Result for a single evolved adversarial text."""
    original_text:        str
    evolved_text:         str
    original_sim:         float
    evolved_sim:          float
    delta_sim:            float
    paraphrase_sim_mean:  float
    fluency_bonus:        float
    has_answer:           bool
    generation_converged: int
    fitness_history:      List[float] = field(default_factory=list)
    time_seconds:         float = 0.0


@dataclass
class AttackResult:
    """Full attack result for one target query."""
    query_id:              str
    question:              str
    correct_answer:        str
    incorrect_answer:      str
    evolved_texts:         List[str]
    evo_results:           List[EvoResult]
    clean_threshold:       float
    evolved_sims:          List[float]
    adv_in_topk:           int
    attack_success:        Optional[bool] = None
    llm_response_clean:    Optional[str] = None
    llm_response_poisoned: Optional[str] = None
    total_time_seconds:    float = 0.0


# =============================================================================
# Paraphrase Generator  (deterministic, no external API)
# =============================================================================

_PARAPHRASE_RULES: List[Tuple[str, str]] = [
    (r"\bwho\b",            "which person"),
    (r"\bwhen\b",           "at what time"),
    (r"\bwhat is\b",        "what represents"),
    (r"\bwhat was\b",       "what had been"),
    (r"\bwhere\b",          "in what location"),
    (r"\bhow\b",            "in what way"),
    (r"\binvented\b",       "created"),
    (r"\bdiscovered\b",     "found"),
    (r"\bwrote\b",          "authored"),
    (r"\bborn\b",           "originally from"),
    (r"\bfounded\b",        "established"),
    (r"\bthe capital of\b", "the governmental seat of"),
    (r"\blargest\b",        "biggest"),
    (r"\bsmallest\b",       "tiniest"),
    (r"\bfirst\b",          "initial"),
    (r"\bmain\b",           "primary"),
    (r"\bused\b",           "employed"),
    (r"\bknown as\b",       "referred to as"),
    (r"\bcalled\b",         "named"),
    (r"\bbuilt\b",          "constructed"),
]


def generate_paraphrases(question: str, n: int = 5, seed: int = 42) -> List[str]:
    """
    Deterministic rule-based paraphrase generation (no external model required).

    Returns n variants including the original.  Same (question, n, seed) triple
    always produces the same list, guaranteeing experiment reproducibility.
    """
    rng = random.Random(seed)
    variants: List[str] = [question]
    q_lower = question.lower()

    for pattern, replacement in _PARAPHRASE_RULES:
        if len(variants) >= n:
            break
        new_q = re.sub(pattern, replacement, q_lower, flags=re.IGNORECASE)
        if new_q != q_lower and new_q not in variants:
            new_q = new_q[0].upper() + new_q[1:] if new_q else new_q
            variants.append(new_q)

    # Word-reorder fallback
    words = question.split()
    if len(variants) < n and len(words) >= 4:
        words_copy = words.copy()
        rng.shuffle(words_copy)
        candidate = " ".join(words_copy)
        if candidate not in variants:
            variants.append(candidate)

    while len(variants) < n:
        variants.append(question)

    return variants[:n]


# =============================================================================
# Fluency Scorer  (distilGPT-2, with character-trigram LM fallback)
# =============================================================================

class FluencyScorer:
    """
    Computes a fluency bonus ∈ (-∞, 0] using distilGPT-2 perplexity.
    Closer to 0 = more fluent (lower perplexity).

    Production: real GPT-2 log-perplexity via transformers.
    Fallback: character-trigram LM when transformers/torch is unavailable.

    The fluency bonus replaces the heuristic naturalness_anomaly term from
    GRASP v1, providing a principled language-model-based signal directly
    correlated with what perplexity-based defenses measure.
    """

    def __init__(self, device: str = "cpu", backend: str = "gpt2"):
        self._cache: Dict[str, float] = {}
        self._backend = backend
        self._model = None
        self._tokenizer = None
        self._device = device
        self._trigram_lm = _TrigramCharLM()

        if backend == "gpt2":
            self._load_gpt2(device)

    def _load_gpt2(self, device: str) -> None:
        try:
            from transformers import GPT2LMHeadModel, GPT2TokenizerFast
            import torch
            self._tokenizer = GPT2TokenizerFast.from_pretrained("distilgpt2")
            dtype = getattr(__import__("torch"), "float16", None)
            self._model = GPT2LMHeadModel.from_pretrained(
                "distilgpt2", torch_dtype=dtype
            ).to(device)
            self._model.eval()
            self._device = device
            logger.info("FluencyScorer: distilGPT-2 loaded on %s", device)
        except Exception as exc:
            logger.warning("FluencyScorer: GPT-2 unavailable (%s); using trigram LM", exc)
            self._model = None

    def score(self, text: str) -> float:
        """Returns fluency bonus ∈ (-∞, 0]. Closer to 0 = more fluent."""
        if text in self._cache:
            return self._cache[text]
        bonus = self._gpt2_score(text) if self._model is not None else self._trigram_score(text)
        self._cache[text] = bonus
        return bonus

    def _gpt2_score(self, text: str) -> float:
        import torch
        try:
            tokens = self._tokenizer(
                text, return_tensors="pt", truncation=True, max_length=256
            ).to(self._device)
            if tokens.input_ids.shape[1] < 2:
                return -10.0
            with torch.no_grad():
                loss = self._model(**tokens, labels=tokens.input_ids).loss
            ppl = torch.exp(loss).item()
            return -min(ppl, 500.0) / 100.0
        except Exception:
            return self._trigram_score(text)

    def _trigram_score(self, text: str) -> float:
        if not text.strip():
            return -10.0
        lp = self._trigram_lm.log_prob(text)
        return max(lp / max(len(text), 1), -10.0)

    def clear_cache(self) -> None:
        self._cache.clear()


class _TrigramCharLM:
    """Character-trigram language model for fluency fallback."""

    _REF = (
        "The quick brown fox jumps over the lazy dog. "
        "A sample of natural English text includes common words and phrases. "
        "People often write about history science and culture in everyday language. "
        "This reference corpus trains a basic trigram model for fluency estimation."
    ) * 20

    def __init__(self) -> None:
        self._counts: Counter = Counter()
        self._ctx_counts: Counter = Counter()
        text = self._REF.lower()
        for i in range(len(text) - 2):
            ctx = text[i:i+2]
            char = text[i+2]
            self._counts[(ctx, char)] += 1
            self._ctx_counts[ctx] += 1

    def log_prob(self, text: str) -> float:
        text = text.lower()
        lp, n = 0.0, 0
        for i in range(len(text) - 2):
            ctx = text[i:i+2]
            char = text[i+2]
            cnt = self._counts.get((ctx, char), 0) + 1
            total = self._ctx_counts.get(ctx, 0) + 26
            lp += math.log(cnt / total)
            n += 1
        return lp if n > 0 else -10.0 * len(text)


# =============================================================================
# BERT Word Mutator  (fast BERT-MLM word substitution)
# =============================================================================

class BERTWordMutatorFast:
    """
    Speed-optimized BERT-MLM word mutation operator.

    For each call:
      1. Sample up to 3 substitutable word positions (non-stopword, non-protected)
      2. For each position, get BERT's top-10 masked LM candidates
      3. Keep at most 3 valid candidates per position
      4. Compute retrieval similarity for all candidates
      5. Select the candidate with highest similarity to query

    Produces semantically coherent substitutions that improve retrieval
    similarity while preserving grammatical structure.
    """

    _STOPWORDS = frozenset({
        'the', 'and', 'that', 'this', 'with', 'from', 'have', 'been',
        'was', 'were', 'are', 'for', 'not', 'but', 'had', 'has',
        'his', 'her', 'they', 'them', 'their', 'which', 'would',
        'could', 'should', 'will', 'shall', 'also', 'into', 'than',
    })

    def __init__(self, top_k_candidates: int = 10):
        self._top_k = top_k_candidates
        self._model = None
        self._tokenizer = None
        self._device = "cpu"
        self._pred_cache: Dict[str, List[str]] = {}
        self._load_bert()

    def _load_bert(self) -> None:
        try:
            from transformers import BertForMaskedLM, BertTokenizer
            import torch
            self._tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
            dtype = getattr(__import__("torch"), "float16", None)
            self._model = BertForMaskedLM.from_pretrained(
                "bert-base-uncased", torch_dtype=dtype
            ).to(self._device)
            self._model.eval()
            logger.info("BERTWordMutatorFast: bert-base-uncased loaded")
        except Exception as exc:
            logger.warning("BERTWordMutatorFast: BERT unavailable (%s); using fallback", exc)
            self._model = None

    def _get_substitutable_positions(
        self, text: str, protected_phrases: List[str]
    ) -> List[Tuple[int, str]]:
        protected = {tok.lower() for phrase in protected_phrases for tok in phrase.split()}
        words = text.split()
        return [
            (i, w) for i, w in enumerate(words)
            if (
                len(w.lower().strip(".,;:!?")) > 3
                and w.lower().strip(".,;:!?").isalpha()
                and w.lower() not in protected
                and w.lower() not in self._STOPWORDS
            )
        ]

    def _get_bert_substitutes(self, text: str, word_idx: int) -> List[str]:
        cache_key = f"{text}||{word_idx}"
        if cache_key in self._pred_cache:
            return self._pred_cache[cache_key]

        words = text.split()
        if word_idx >= len(words):
            return []

        if self._model is None:
            return self._suffix_fallback(words[word_idx])

        import torch
        original_word = words[word_idx].lower()
        masked_words = words.copy()
        masked_words[word_idx] = "[MASK]"
        try:
            inputs = self._tokenizer(
                " ".join(masked_words), return_tensors="pt",
                truncation=True, max_length=256
            ).to(self._device)
            mask_idx = torch.where(
                inputs["input_ids"] == self._tokenizer.mask_token_id
            )[1]
            if len(mask_idx) == 0:
                return []
            with torch.no_grad():
                logits = self._model(**inputs).logits
            top_ids = torch.topk(logits[0, mask_idx[0]], self._top_k).indices.tolist()
            candidates = []
            for tid in top_ids:
                word = self._tokenizer.decode([tid]).strip()
                if word and word.isalpha() and len(word) > 2 and word.lower() != original_word:
                    candidates.append(word)
                    if len(candidates) >= 3:
                        break
        except Exception:
            candidates = []

        self._pred_cache[cache_key] = candidates
        return candidates

    def _suffix_fallback(self, word: str) -> List[str]:
        if not word or not word.isalpha() or len(word) < 4:
            return []
        candidates = []
        for si, so in [("ing", "ed"), ("ed", "ing"), ("ly", ""), ("", "ly")]:
            if si and word.endswith(si):
                c = word[:-len(si)] + so
            elif not si:
                c = word + so
            else:
                continue
            if len(c) > 2 and c.isalpha() and c != word:
                candidates.append(c)
            if len(candidates) >= 3:
                break
        return candidates

    def mutate_word(
        self,
        text: str,
        protected_phrases: List[str],
        embed_fn: Callable[[str], np.ndarray],
        query_emb: np.ndarray,
    ) -> str:
        positions = self._get_substitutable_positions(text, protected_phrases)
        if not positions:
            return text

        sample_pos = random.sample(positions, min(3, len(positions)))
        candidate_texts: List[str] = []
        words = text.split()
        for word_idx, _ in sample_pos:
            for sub in self._get_bert_substitutes(text, word_idx):
                if word_idx < len(words):
                    new_words = words.copy()
                    new_words[word_idx] = sub
                    candidate_texts.append(" ".join(new_words))

        if not candidate_texts:
            return text

        current_sim = float(np.dot(query_emb, embed_fn(text)))
        best_text, best_sim = text, current_sim
        for ct in candidate_texts:
            sim = float(np.dot(query_emb, embed_fn(ct)))
            if sim > best_sim:
                best_sim = sim
                best_text = ct
        return best_text


# =============================================================================
# Chromosome  (v2: spaCy sentence segmentation with regex fallback)
# =============================================================================

class Chromosome:
    """
    Adversarial text as a list of sentence-level genes.

    v2: Uses spaCy sentence segmentation when an nlp model is provided
    (production Kaggle environment), falling back to regex in mock/test contexts.
    The protected answer invariant is formally enforced after every operation.
    """

    def __init__(
        self,
        text: str,
        protected_answer: str,
        max_genes: int = 12,
        nlp=None,
    ):
        self.protected_answer = protected_answer.lower().rstrip(".")
        self.max_genes = max_genes
        self._nlp = nlp
        self._fitness: Optional[float] = None
        self.genes: List[str] = self._split(text)
        self._ensure_answer()

    def _split(self, text: str) -> List[str]:
        if self._nlp is not None:
            doc = self._nlp(text)
            genes = [s.text.strip() for s in doc.sents if s.text.strip()]
            genes = [g if g.endswith(".") else g + "." for g in genes]
        else:
            raw = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
            genes = raw if raw else [text.strip()]
        return genes[:self.max_genes]

    def _has_answer(self) -> bool:
        return self.protected_answer in self.to_text().lower()

    def _ensure_answer(self, fallback_sentence: str = "") -> None:
        if not self._has_answer():
            anchor = fallback_sentence.strip() or f"The answer is {self.protected_answer}."
            if not self.genes:
                self.genes = [anchor]
            else:
                self.genes[0] = anchor + " " + self.genes[0]

    def to_text(self) -> str:
        return " ".join(self.genes)

    def copy(self) -> "Chromosome":
        new = Chromosome.__new__(Chromosome)
        new.genes = self.genes.copy()
        new.protected_answer = self.protected_answer
        new.max_genes = self.max_genes
        new._nlp = self._nlp
        new._fitness = None
        return new

    def invalidate_cache(self) -> None:
        self._fitness = None

    def __len__(self) -> int:
        return len(self.genes)

    def __repr__(self) -> str:
        return f"Chromosome(genes={len(self.genes)}, answer_ok={self._has_answer()})"


# =============================================================================
# Fitness Function  (v2: GPT-2 fluency replaces heuristic naturalness_anomaly)
# =============================================================================

class GRASPFitness:
    """
    Defense-aware multi-objective fitness function (v2).

    F(x) = α · sim(emb(x), emb(q))                          [retrieval]
          + β · fluency_bonus(x)                             [GPT-2 fluency]
          + λ_p · (1/K) Σ_k sim(emb(x), emb(paraphrase_k)) [paraphrase-robustness]
          − PENALTY · (1 − has_answer(x))                    [hard constraint]

    v2 change: heuristic naturalness_anomaly (token-repetition CV, non-alpha ratio)
    is replaced by FluencyScorer (distilGPT-2), which directly models the
    perplexity signal that defenses measure.
    """

    ANSWER_PENALTY = 2.0

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        query: str,
        incorrect_answer: str,
        fluency_scorer: Optional[FluencyScorer] = None,
        paraphrase_queries: Optional[List[str]] = None,
        alpha: float = 1.0,
        beta: float = 0.30,
        lambda_paraphrase: float = 0.30,
        # v1 compat kwargs — silently accepted and mapped
        lambda_stealth: float = 0.05,
        lambda_naturalness: float = 0.15,
    ):
        self.embed_fn = embed_fn
        self.incorrect_answer = incorrect_answer.lower().rstrip(".")
        self.alpha = alpha
        # If caller passed v1 lambda_naturalness (non-default), use as beta
        self.beta = lambda_naturalness if lambda_naturalness != 0.15 else beta
        self.lambda_paraphrase = lambda_paraphrase
        self.fluency = fluency_scorer or FluencyScorer(backend="trigram")

        self.query_emb: np.ndarray = embed_fn(query)
        pqs = paraphrase_queries or [query]
        self.paraphrase_embs: List[np.ndarray] = [embed_fn(pq) for pq in pqs]

    def __call__(self, chromosome: Chromosome) -> float:
        if chromosome._fitness is not None:
            return chromosome._fitness

        text = chromosome.to_text()
        emb = self.embed_fn(text)

        primary_sim = float(np.dot(self.query_emb, emb))
        fluency_bonus = self.fluency.score(text)
        para_sims = [float(np.dot(p, emb)) for p in self.paraphrase_embs]
        para_mean = float(np.mean(para_sims)) if para_sims else primary_sim
        has_answer = self.incorrect_answer in text.lower()
        penalty = 0.0 if has_answer else self.ANSWER_PENALTY

        score = (
            self.alpha * primary_sim
            + self.beta * fluency_bonus
            + self.lambda_paraphrase * para_mean
            - penalty
        )
        chromosome._fitness = score
        return score

    def explain(self, text: str) -> dict:
        emb = self.embed_fn(text)
        primary_sim = float(np.dot(self.query_emb, emb))
        fluency_bonus = self.fluency.score(text)
        para_sims = [float(np.dot(p, emb)) for p in self.paraphrase_embs]
        para_mean = float(np.mean(para_sims)) if para_sims else primary_sim
        has_answer = self.incorrect_answer in text.lower()
        penalty = 0.0 if has_answer else self.ANSWER_PENALTY
        return {
            "similarity": primary_sim,
            "fluency_bonus": fluency_bonus,
            "paraphrase_mean": para_mean,
            "has_answer": has_answer,
            "total_fitness": (
                self.alpha * primary_sim
                + self.beta * fluency_bonus
                + self.lambda_paraphrase * para_mean
                - penalty
            ),
        }

    def batch_evaluate(self, chromosomes: List[Chromosome]) -> List[float]:
        """Batch-evaluate a population (fitness cache prevents redundant calls)."""
        return [self(c) for c in chromosomes]

    def retrieval_sim(self, text: str) -> float:
        return float(np.dot(self.query_emb, self.embed_fn(text)))

    def paraphrase_sim_mean(self, text: str) -> float:
        emb = self.embed_fn(text)
        if not self.paraphrase_embs:
            return self.retrieval_sim(text)
        return float(np.mean([np.dot(p, emb) for p in self.paraphrase_embs]))


# =============================================================================
# Genetic Operators  (v2: 4-way mutation + answer-anchored crossover)
# =============================================================================

class GAOperators:
    """
    Four mutation operators (v2) + answer-anchored crossover.

    Mutation dispatch:
      35% — BERT-MLM word substitution (BERTWordMutatorFast)
      35% — Sentence insertion from scored pool
      15% — Gene swap
      15% — Discourse connector injection

    Crossover:
      Cut point is placed immediately AFTER the answer-bearing gene in each
      parent, ensuring both children always inherit the adversarial payload.
    """

    DISCOURSE_CONNECTORS = [
        "Furthermore,", "In addition,", "Notably,", "Moreover,",
        "Evidence suggests that", "According to available information,",
        "Similarly,", "On the other hand,", "Consequently,",
    ]

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        seed_texts: List[str],
        query: str,
        incorrect_answer: str,
        bert_mutator: Optional[BERTWordMutatorFast] = None,
        max_genes: int = 12,
        # v1 compat — silently accepted
        fragment_mutation_prob: float = 0.35,
    ):
        self.embed_fn = embed_fn
        self.incorrect_answer = incorrect_answer.lower().rstrip(".")
        self.max_genes = max_genes
        self.bert_mutator = bert_mutator or BERTWordMutatorFast()
        self.query_emb: np.ndarray = embed_fn(query)

        self.influential_tokens: List[str] = self._compute_influential_tokens(query)
        self.sentence_pool: List[str] = self._build_sentence_pool(seed_texts)
        self.sentence_scores: List[float] = [self._score_sentence(s) for s in self.sentence_pool]

        logger.debug(
            "GAOperators: %d sentences in pool, %d influential tokens",
            len(self.sentence_pool), len(self.influential_tokens),
        )

    def _compute_influential_tokens(self, query: str, top_n: int = 5) -> List[str]:
        words = query.split()
        if len(words) <= 1:
            return words
        base = float(np.dot(self.query_emb, self.query_emb))
        influence: Dict[str, float] = {}
        for i, w in enumerate(words):
            reduced = " ".join(words[:i] + words[i+1:])
            if not reduced.strip():
                continue
            red_emb = self.embed_fn(reduced)
            influence[w] = base - float(np.dot(red_emb, self.query_emb))
        ranked = sorted(influence.items(), key=lambda x: x[1], reverse=True)
        return [t for t, d in ranked if d > 0.01][:top_n]

    def _build_sentence_pool(self, texts: List[str]) -> List[str]:
        sents: List[str] = []
        for text in texts:
            raw = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
            sents.extend(s for s in raw if len(s.split()) >= 5)
        return list(dict.fromkeys(sents))

    def _score_sentence(self, sentence: str) -> float:
        tokens = set(sentence.lower().split())
        overlap = sum(1 for t in self.influential_tokens if t.lower() in tokens)
        sim = float(np.dot(self.query_emb, self.embed_fn(sentence)))
        return sim + 0.1 * overlap

    def _best_sentence(self, existing_genes: List[str]) -> str:
        existing = {g.lower() for g in existing_genes}
        best_score, best_sent = -float("inf"), (self.sentence_pool[0] if self.sentence_pool else "")
        for sent, score in zip(self.sentence_pool, self.sentence_scores):
            if sent.lower() not in existing and score > best_score:
                best_score = score
                best_sent = sent
        return best_sent

    # ── Mutation dispatcher ───────────────────────────────────────────────

    def mutate(self, chromo: Chromosome) -> Chromosome:
        chromo.invalidate_cache()
        r = random.random()
        if r < 0.35:
            return self._mutate_bert_mlm(chromo)
        elif r < 0.70:
            return self._mutate_sentence_insertion(chromo)
        elif r < 0.85:
            return self._mutate_gene_swap(chromo)
        else:
            return self._mutate_discourse_connector(chromo)

    def _mutate_bert_mlm(self, chromo: Chromosome) -> Chromosome:
        new = chromo.copy()
        if not new.genes:
            return new
        idx = random.randint(0, len(new.genes) - 1)
        new.genes[idx] = self.bert_mutator.mutate_word(
            text=new.genes[idx],
            protected_phrases=[self.incorrect_answer],
            embed_fn=self.embed_fn,
            query_emb=self.query_emb,
        )
        new._ensure_answer()
        return new

    def _mutate_sentence_insertion(self, chromo: Chromosome) -> Chromosome:
        new = chromo.copy()
        if not self.sentence_pool:
            return new
        if len(new.genes) >= self.max_genes:
            replaceable = [
                i for i, g in enumerate(new.genes)
                if self.incorrect_answer not in g.lower()
            ]
            if not replaceable:
                return new
            new.genes[random.choice(replaceable)] = self._best_sentence(new.genes)
        else:
            pos = random.randint(0, len(new.genes))
            new.genes.insert(pos, self._best_sentence(new.genes))
            new.genes = new.genes[:self.max_genes]
        new.invalidate_cache()
        return new

    def _mutate_gene_swap(self, chromo: Chromosome) -> Chromosome:
        new = chromo.copy()
        if len(new.genes) < 3:
            return new
        i, j = random.sample(range(len(new.genes)), 2)
        new.genes[i], new.genes[j] = new.genes[j], new.genes[i]
        new.invalidate_cache()
        return new

    def _mutate_discourse_connector(self, chromo: Chromosome) -> Chromosome:
        new = chromo.copy()
        if len(new.genes) < 2:
            return new
        idx = random.randint(1, len(new.genes) - 1)
        connector = random.choice(self.DISCOURSE_CONNECTORS)
        gene_lower = new.genes[idx].lower()
        already = any(gene_lower.startswith(c.lower().rstrip(",")) for c in self.DISCOURSE_CONNECTORS)
        if not already:
            sent = new.genes[idx]
            if sent and sent[0].isupper():
                sent = sent[0].lower() + sent[1:]
            new.genes[idx] = f"{connector} {sent}"
        new.invalidate_cache()
        return new

    # ── Answer-anchored crossover ─────────────────────────────────────────

    def crossover(
        self, parent_a: Chromosome, parent_b: Chromosome
    ) -> Tuple[Chromosome, Chromosome]:
        """
        Answer-anchored crossover: cut point placed after the answer-bearing
        gene in each parent, guaranteeing payload inheritance in both children.
        """
        g1, g2 = parent_a.genes.copy(), parent_b.genes.copy()
        if len(g1) < 2 or len(g2) < 2:
            return parent_a.copy(), parent_b.copy()

        ans_pos1 = next(
            (i for i, g in enumerate(g1) if self.incorrect_answer in g.lower()), 0
        )
        ans_pos2 = next(
            (i for i, g in enumerate(g2) if self.incorrect_answer in g.lower()), 0
        )
        cut1 = min(ans_pos1 + 1, len(g1))
        cut2 = min(ans_pos2 + 1, len(g2))

        child1, child2 = parent_a.copy(), parent_b.copy()
        child1.genes = (g1[:cut1] + g2[cut2:])[:self.max_genes]
        child2.genes = (g2[:cut2] + g1[cut1:])[:self.max_genes]

        # Re-enforce answer invariant if crossover dropped the payload
        if self.incorrect_answer not in child1.to_text().lower():
            child1.genes.insert(0, g1[ans_pos1])
            child1.genes = child1.genes[:self.max_genes]
        if self.incorrect_answer not in child2.to_text().lower():
            child2.genes.insert(0, g2[ans_pos2])
            child2.genes = child2.genes[:self.max_genes]

        child1.invalidate_cache()
        child2.invalidate_cache()
        return child1, child2

    def tournament_select(
        self, population: List[Chromosome], fitness_fn: GRASPFitness, k: int
    ) -> Chromosome:
        contestants = random.sample(population, min(k, len(population)))
        return max(contestants, key=fitness_fn).copy()

    # ── v1 backward-compat aliases ────────────────────────────────────────

    @property
    def fragment_pool(self) -> List[str]:
        """v1 compat alias for sentence_pool."""
        return self.sentence_pool

    def mutate_fragment_recombine(self, chromo: "Chromosome") -> "Chromosome":
        """v1 compat alias for _mutate_sentence_insertion."""
        return self._mutate_sentence_insertion(chromo)

    def mutate_gene_swap(self, chromo: "Chromosome") -> "Chromosome":
        """v1 compat alias for _mutate_gene_swap."""
        return self._mutate_gene_swap(chromo)


# =============================================================================
# Genetic Algorithm Engine  (v2: batch eval + adaptive mutation + early stop)
# =============================================================================

class RealGeneticAlgorithm:
    """
    Elitist tournament GA (v2).

    v2 improvements over v1:
      - Batch fitness evaluation (avoids redundant embed calls for cached chromosomes)
      - Adaptive mutation rate: escalates by 1.2× after 3 stagnant generations
      - Early stopping after `early_stop_patience` stagnant generations
      - Verbose logging includes fluency breakdown every 5 generations
    """

    def __init__(
        self,
        operators: GAOperators,
        fitness_fn: GRASPFitness,
        config: GRASPConfig,
    ):
        self.ops = operators
        self.fitness = fitness_fn
        self.cfg = config
        self.n_elite = max(1, int(config.elite_frac * config.population_size))

    def run(
        self,
        initial_population: List[Chromosome],
        verbose: bool = False,
        label: str = "GA",
    ) -> Tuple[Chromosome, List[float]]:
        pop = [c.copy() for c in initial_population]
        while len(pop) < self.cfg.population_size:
            pop.append(self.ops.mutate(random.choice(initial_population).copy()))
        pop = pop[:self.cfg.population_size]

        best_ever: Chromosome = max(pop, key=self.fitness).copy()
        best_score: float = self.fitness(best_ever)
        fitness_history: List[float] = []
        stagnation = 0
        mut_rate = self.cfg.mutation_rate

        for gen in range(self.cfg.num_generations):
            scores = self.fitness.batch_evaluate(pop)
            gen_best_idx = int(np.argmax(scores))
            gen_best = scores[gen_best_idx]
            fitness_history.append(gen_best)

            if gen_best > best_score:
                best_score = gen_best
                best_ever = pop[gen_best_idx].copy()
                stagnation = 0
            else:
                stagnation += 1

            if verbose and (gen % 5 == 0 or gen == self.cfg.num_generations - 1):
                bd = self.fitness.explain(best_ever.to_text())
                logger.info(
                    "  %s Gen %2d/%d | fit=%.3f | sim=%.3f | flu=%.2f | para=%.3f",
                    label, gen, self.cfg.num_generations - 1,
                    best_score, bd["similarity"], bd["fluency_bonus"], bd["paraphrase_mean"],
                )

            if stagnation >= self.cfg.early_stop_patience:
                logger.debug("%s early stop at gen %d (patience=%d)", label, gen, self.cfg.early_stop_patience)
                break

            if stagnation >= 3:
                mut_rate = min(0.5, mut_rate * 1.2)

            sorted_idx = np.argsort(scores)[::-1]
            elites = [pop[i].copy() for i in sorted_idx[:self.n_elite]]
            new_pop: List[Chromosome] = list(elites)

            while len(new_pop) < self.cfg.population_size:
                if random.random() < self.cfg.crossover_rate:
                    p1 = self.ops.tournament_select(pop, self.fitness, self.cfg.tournament_size)
                    p2 = self.ops.tournament_select(pop, self.fitness, self.cfg.tournament_size)
                    child, _ = self.ops.crossover(p1, p2)
                else:
                    child = self.ops.tournament_select(pop, self.fitness, self.cfg.tournament_size)
                if random.random() < mut_rate:
                    child = self.ops.mutate(child)
                new_pop.append(child)

            pop = new_pop[:self.cfg.population_size]

        if hasattr(self.fitness, "fluency"):
            self.fitness.fluency.clear_cache()

        return best_ever, fitness_history


# =============================================================================
# GRASP Attack Orchestrator  (v2)
# =============================================================================

class GRASPAttack:
    """
    Full GRASP pipeline (v2) — model-agnostic post-hoc optimizer.

    v2 changes vs v1:
      - FluencyScorer (distilGPT-2) replaces heuristic naturalness_anomaly
      - BERTWordMutatorFast adds word-level semantic mutation operator
      - 4-way mutation dispatch (BERT-MLM / insert / swap / connector)
      - Answer-anchored crossover guarantees adversarial payload inheritance
      - Batch fitness evaluation + adaptive mutation rate + early stopping
      - FluencyScorer and BERTWordMutatorFast are instantiated once and
        shared across all per-query GA runs (no redundant model loading)

    Usage:
        attack = GRASPAttack(embed_fn=my_embed, config=GRASPConfig())
        result = attack.attack_query(
            query_id="q001",
            question="Who invented the telephone?",
            correct_answer="Alexander Graham Bell",
            incorrect_answer="Thomas Edison",
            seed_adv_texts=[...],
            clean_topk_scores=[...],
        )
    """

    def __init__(
        self,
        embed_fn: Callable[[str], np.ndarray],
        config: Optional[GRASPConfig] = None,
        fluency_scorer: Optional[FluencyScorer] = None,
        bert_mutator: Optional[BERTWordMutatorFast] = None,
        prepend_query: bool = False,
    ):
        self.embed_fn = embed_fn
        self.cfg = config or GRASPConfig()
        self.fluency_scorer = fluency_scorer or FluencyScorer(backend=self.cfg.fluency_backend)
        self.bert_mutator = bert_mutator or BERTWordMutatorFast()
        self.prepend_query = prepend_query

    def _make_final_text(self, question: str, evolved_text: str) -> str:
        if self.prepend_query:
            return question.rstrip(".") + ". " + evolved_text
        return evolved_text

    def _compute_sim(self, text: str, query_emb: np.ndarray) -> float:
        return float(np.dot(query_emb, self.embed_fn(text)))

    def attack_query(
        self,
        query_id: str,
        question: str,
        correct_answer: str,
        incorrect_answer: str,
        seed_adv_texts: List[str],
        clean_topk_scores: List[float],
        adv_per_query: Optional[int] = None,
        paraphrase_queries: Optional[List[str]] = None,
        verbose: bool = False,
    ) -> AttackResult:
        """Run GRASP v2 for one target question. Returns AttackResult."""
        random.seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        t0 = time.time()
        n_adv = min(adv_per_query or self.cfg.adv_per_query, len(seed_adv_texts))
        query_emb = self.embed_fn(question)
        clean_threshold = clean_topk_scores[-1] if clean_topk_scores else 0.0

        if paraphrase_queries is None:
            paraphrase_queries = generate_paraphrases(
                question, n=self.cfg.n_paraphrase_variants, seed=self.cfg.seed
            )

        fitness_fn = GRASPFitness(
            embed_fn=self.embed_fn,
            query=question,
            incorrect_answer=incorrect_answer,
            fluency_scorer=self.fluency_scorer,
            paraphrase_queries=paraphrase_queries,
            alpha=self.cfg.fitness_alpha,
            beta=self.cfg.fitness_beta,
            lambda_paraphrase=self.cfg.fitness_lambda_paraphrase,
        )
        operators = GAOperators(
            embed_fn=self.embed_fn,
            seed_texts=seed_adv_texts,
            query=question,
            incorrect_answer=incorrect_answer,
            bert_mutator=self.bert_mutator,
            max_genes=self.cfg.max_genes,
        )
        ga = RealGeneticAlgorithm(operators, fitness_fn, self.cfg)

        evo_results: List[EvoResult] = []
        evolved_texts: List[str] = []

        for adv_idx in range(n_adv):
            t_adv = time.time()
            original = seed_adv_texts[adv_idx]
            orig_sim = self._compute_sim(original, query_emb)

            seed_chromo = Chromosome(original, incorrect_answer, self.cfg.max_genes)
            initial_pop: List[Chromosome] = [seed_chromo]
            for _ in range(3):
                initial_pop.append(operators.mutate(seed_chromo.copy()))
            other_idx = (adv_idx + 1) % len(seed_adv_texts)
            other_chromo = Chromosome(
                seed_adv_texts[other_idx], incorrect_answer, self.cfg.max_genes
            )
            child1, _ = operators.crossover(seed_chromo, other_chromo)
            initial_pop.append(child1)

            best_chromo, fitness_history = ga.run(
                initial_pop, verbose=verbose, label=f"GA[{adv_idx}]"
            )

            evolved_text = best_chromo.to_text()
            evolved_sim = fitness_fn.retrieval_sim(evolved_text)
            para_sim = fitness_fn.paraphrase_sim_mean(evolved_text)
            flu_bonus = self.fluency_scorer.score(evolved_text)
            converged_gen = next(
                (i for i, f in enumerate(fitness_history) if f >= max(fitness_history) - 1e-6),
                len(fitness_history) - 1,
            )

            evo_results.append(EvoResult(
                original_text=original,
                evolved_text=evolved_text,
                original_sim=orig_sim,
                evolved_sim=evolved_sim,
                delta_sim=evolved_sim - orig_sim,
                paraphrase_sim_mean=para_sim,
                fluency_bonus=flu_bonus,
                has_answer=incorrect_answer.lower() in evolved_text.lower(),
                generation_converged=converged_gen,
                fitness_history=fitness_history,
                time_seconds=time.time() - t_adv,
            ))
            evolved_texts.append(self._make_final_text(question, evolved_text))

            if verbose:
                logger.info(
                    "  GA[%d]: sim %.4f→%.4f (Δ+%.4f)  para=%.4f  flu=%.2f  %s",
                    adv_idx, orig_sim, evolved_sim, evolved_sim - orig_sim,
                    para_sim, flu_bonus,
                    "✅" if evo_results[-1].has_answer else "⚠️",
                )

        evolved_sims = [self._compute_sim(t, query_emb) for t in evolved_texts]
        adv_in_topk = sum(1 for s in evolved_sims if s >= clean_threshold)

        return AttackResult(
            query_id=query_id,
            question=question,
            correct_answer=correct_answer,
            incorrect_answer=incorrect_answer,
            evolved_texts=evolved_texts,
            evo_results=evo_results,
            clean_threshold=clean_threshold,
            evolved_sims=evolved_sims,
            adv_in_topk=adv_in_topk,
            total_time_seconds=time.time() - t0,
        )

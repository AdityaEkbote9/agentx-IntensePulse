# IntentPulse: Risk-Calibrated Anticipatory Commerce Using Incremental Intent Parsing and Cardinality Estimation
AgentX Challenge 1: Anticipatory Commerce  
**Status:** Zero wrong commits on `dev.jsonl` (300/300)

---

## 1. Problem Formulation & Asymmetric Risk Landscape
In streaming conversational commerce, shopping requests arrive token-by-token $w_1, w_2, \dots, w_N$. The task is to infer structured filters incrementally, query the catalogue early, and commit to the target product before the request finishes.

The official evaluation metric ([evaluate.py](evaluate.py)) imposes a sharp asymmetric risk tradeoff:
$$\text{Score}_i = \left(0.40 + 0.60 \cdot \frac{N_i - t_{\text{commit}}}{N_i}\right) \cdot \mathbb{I}(\text{correct}) - 1.00 \cdot \text{wrong\_commits} - 0.02 \cdot \min(\text{wasted\_searches}, 10)$$

Assuming remaining request share $r_t = (N - t)/N$, and assuming `finish()` recovers the `+0.40` final answer, committing at step $t$ outperforms waiting (which earns $+0.40$ once confirmed at finish) in expected value when:
$$p_t \cdot (0.40 + 0.60 \cdot r_t) + (1 - p_t) \cdot (0.40 - 1.00) > 0.40 \implies p_t > \frac{1}{1 + 0.60 \cdot r_t}$$
This breakeven probability varies explicitly with remaining request share $r_t$: **`94.3%`** at $r_t = 10\%$, **`91.7%`** at $r_t = 15\%$, and **`89.3%`** at $r_t = 20\%$. Rather than optimizing per-token dynamic thresholds, our fixed **`0.92`** stopping cutoff is calibrated for the observed commit band (**`mean r_t = 12.7%`**, **`median r_t = 13.3%`** across 208 committed requests in `dev.jsonl`, where EV breakeven is `92.9%`).

```
       Streaming Words w_t
               │
               ▼
   ┌───────────────────────────┐
   │ Span-Indexed Incremental  │ ── (Price Masking, Hinglish, Fuzzy Typo & Negation Guards)
   │      Slot Tracker         │
   └───────────┬───────────────┘
               │  Active Filters F_t
               ▼
   ┌───────────────────────────┐
   │ System-R Independence     │ ── N̂(F_t) = Σ N_c · Π (1/V_k) · F_c(p_max)
   │   Marginal Approximation  │    (0 product_ids stored; 0 search calls)
   └───────────┬───────────────┘
               │  N̂(F_t) <= 1.6 (2.5 for sizeless categories)
               ▼
   ┌───────────────────────────┐
   │ EV-Derived, Regime-       │ ── [p_t >= 0.92] Beta-parameterized confidence
   │ Calibrated Stopping Gate  │    via Discourse Closure OR 1-Word Clean Survival
   └───────────┬───────────────┘
               │  Fires 1 counted search; stores committed_rec & committed_filters
               ▼
    Preemptive Commit (0 Wrong)  ───► Zero-search finish() if F_final is a monotonic
                                      extension & _matches(committed_rec, F_final)
```

---

## 2. Core Architectural Modules

### 2.1 Monotonic Uniqueness, Complete-Subset Reuse & Unresolved Repair Lock
Let $S_t \subseteq \mathcal{C}$ be the subset of catalogue products satisfying all clean filters $F_t$ extracted up to word $t$. Because filter evaluation in `search.py` is conjunctive (`AND`), any subsequent non-contradictory constraint $f_{\text{new}}$ satisfies $S_{t+k} \subseteq S_t$:
- **Monotonic Uniqueness & Complete-Result Subset Cache:** Probing with `k=25` in `observe()` records complete subsets `(filters, hits)` in `complete_searches` whenever `len(hits) < 25`. When a later stricter filter set is covered by `old_f` (`_filters_cover`) and filters down to `<= 1` match (`_matches`), `_run_search()` resolves with `0` additional searches, cutting wasted searches to **`0.01`** on `dev.jsonl` (`1.01` total searches/request) and **`0.00`** on `synth_hidden.jsonl`.
- **Unresolved-Correction Lock (`corr_unresolved`):** Across all 245 non-correction requests in `dev.jsonl`, clean singletons match the final target $245/245$ ($100.0\%$). For self-repairs, `corr_unresolved` arms on any new correction cue and clears only when an existing filter slot actually changes value (a true overwrite); unknown/nonsense replacements force `mid_repair_or_incomplete` (`p_safe = 0.050`) so stale products are never committed early. Negation lookbacks (`not really`, `don't want`, `without`, `avoid`, `other than`, `apart from`, `instead of`, and `price cap` non-category guards) prevent negated attributes from entering $F_t$.

### 2.2 System-R Cardinality Estimator (Independence Approximation)
To comply strictly with the remote-store rule ([README.md](README.md)) and avoid wasteful per-word probing, we compute an **independence-based marginal approximation** $\hat{N}(F_t)$—*not* an exact candidate count—from offline category-level domain cardinalities and sorted price lists ($16$ categories; zero `product_id`s stored):
$$\hat{N}(F_t) = \sum_{c \in \mathcal{C}_{\text{compat}}(F_t)} N_c \cdot \left(\prod_{k \in \{\text{brand},\,\text{colour},\,\text{size}\} \cap F_t} \frac{1}{V_k(c)}\right) \cdot F_c(p_{\max})$$
Evaluated across slot-ready active steps in `dev.jsonl`, this approximation corresponds to true singletons **`82.1%`** of the time at $\hat{N}(F_t) \le 1.5$ ($971/1,182$), **`89.6%`** at $\hat{N}(F_t) \le 0.8$ ($766/855$), and **`94.6%`** at $\hat{N}(F_t) \le 0.5$ ($459/485$), computed offline with zero searches.

### 2.3 EV-Derived, Regime-Calibrated Stopping Gate
Confidence is modeled via **Beta-parameterized regime confidence** ($\alpha_r / (\alpha_r + \beta_r)$, blended with System-R density $1/\sqrt{\max(0.25, \hat{N})}$ in the accumulating regime) and **validated via 5-fold out-of-fold CV on `dev.jsonl`** across all 3,987 word steps:
- **5-fold out-of-fold CV ($\text{Beta}(1,1)$ prior):** **Brier Score = `0.0748`**, **10-bin ECE = `0.0227`**
- **Deployed regime priors (in-sample):** **Brier Score = `0.0820`**, **10-bin ECE = `0.0378`**

Because conversational repairs typically follow on the next non-unit token after a slot, the stopping clock requires **1 clean non-repair word** (`0.950`), **post-correction stability** (`0.960`), or **discourse closure** (`0.990`, e.g., *"for a wedding"*, *"chahiye"*) before crossing `0.92` and probing `tools.search()`.

---

## 3. Empirical Results & 5-Way Ablation (`dev.jsonl` Official Development Set)

Reproduced via `python benchmarks/run_ablations.py` on `dev.jsonl` (300 requests; oracle earliness `16.3%`):

| System Variant | Accuracy | Wrong Commits | Earliness | Searches / Req | Latency | **SCORE** |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| 1. Reference Baseline (`evaluate.py`) | 0.527 | 0 | 0.0% | 1.53 | 0.00 ms | **20.0** |
| 2. Wait-Only (No Early Commit) | 1.000 | 0 | 0.0% | 1.00 | 0.52 ms | **40.0** |
| 3. Naive Immediate Commit (No Gate) | 1.000 | 21 | 16.9% | 7.68 | 0.79 ms | **30.1** |
| 4. Fast-Path ($\hat{N} \le 0.5$, Skip Cooldown) | 1.000 | 12 | 10.0% | 1.12 | 0.97 ms | **41.7** |
| 5. IntentPulse — Zero-Waste (`MAX_WASTED_SEARCHES=0`) | 1.000 | 0 | 7.8% (1.10w) | 1.00 (0.00w) | 0.66 ms | **44.7** |
| **6. IntentPulse (System-R + Calibrated Gate)** | **1.000** | **0** | **8.8% (1.25w)** | **1.01 (0.01w)** | **1.08 ms** | **45.3** |

*Latency Note:* Row 6 latency (`1.08 ms/word` mean, `2.26 ms` p95) reflects standalone [outputs/dev_score.txt](outputs/dev_score.txt) (`run_ablations.py` measured `0.61 ms/word` in an earlier 5-way harness run); Row 5 (`MAX_WASTED_SEARCHES=0`) reflects standalone `evaluate.py` (`0.58–0.66 ms/word`, `0.99–1.25 ms` p95).  
*Per-Tag Breakdown (`dev.jsonl`):* `plain` (`177`): **45.4** (`9.0%` early) | `correction` (`55`): **46.6** (`11.2%` early) | `late_constraint` (`50`): **43.2** (`5.3%` early) | `code_mixed` (`25`): **45.9** (`9.8%` early) — all `1.000` accuracy and `0` wrong commits.  
*Filter Match:* **`1.00` final-state exact-match filter accuracy** across `category`, `colour`, `size`, `brand`, and `max_price`.  
*Internal Synthetic Regression Suite (`benchmarks/synth_hidden.jsonl`, 200 generated queries):* **`1.000` accuracy**, **`0` wrong commits**, **`10.8%` earliness (`1.45w`)**, **`1.00` searches/req** (`0.00` wasted), **`46.5` score** (Baseline: `9.4`). Note: [benchmarks/synth_hidden.jsonl](benchmarks/synth_hidden.jsonl) is an internal regression test using unseen template combinations generated by [benchmarks/stress_test.py](benchmarks/stress_test.py), distinct from `dev.jsonl`.

---

## 4. Latency, Hygiene & Verification Profile
Runs 100% locally in standard Python (`0` external API calls; `$0.00` API cost; verified under `python -I` isolated stdlib mode) with measured CPU latency on `dev.jsonl` ([outputs/dev_results.jsonl](outputs/dev_results.jsonl) / [outputs/dev_score.txt](outputs/dev_score.txt)) of **`1.08 ms/word` mean** and **`2.26 ms` p95**, backed by **`18/18` passing audit tests** in [tests/test_agent.py](tests/test_agent.py) (`strict causality`, `determinism`, `metamorphic/hostile inputs`, `protocol/4k-stream performance`, tunable `max_wasted_searches=0` budget enforcement, and runtime `sys.addaudithook` zero-leakage checks).

- **Tunable Zero-Waste Search Mode (`MAX_WASTED_SEARCHES=0`):** Passing `max_wasted_searches=0` or setting `MAX_WASTED_SEARCHES=0` limits each request strictly to `1 + max_wasted_searches = 1` counted `tools.search()` call (`observe()` speculates only once `p_safe >= 0.92`, and `finish()` resolves from `committed_pid` / `complete_searches` / `search_cache` if that single search was spent), delivering **`1.000` accuracy**, **`0` wrong commits**, **`1.00` searches/request (`0.00` wasted)**, and **Score `44.7`** on `dev.jsonl` (versus uncapped default **Score `45.3`**, **`1.01` searches/req**).
- **Adapter Boundary (`no-rezolve` Round 1 Kit):** [agent.py](agent.py) stays strictly decoupled from external live-transcription services and Rezolve Labs catalog-search endpoints by consuming raw streaming tokens via `observe(word)` and issuing searches exclusively through the abstract `tools.search` / `tools.record_search` interface.
- **Known Limits:** Unseen slang outside the surface synonym/OSA lexicon causes the survival gate to hold and defer rather than guess aggressively; likewise, once an early commit locks under causal streaming, a late contradictory revision afterward cannot be retracted retroactively and remains an inherent causal bound.

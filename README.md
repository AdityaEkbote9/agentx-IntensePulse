# IntentPulse — Knowing When to Commit in Anticipatory Commerce

**IIT Bombay Techfest 2026–27 · AgentX: The Agentic Commerce Challenge · Problem Statement 1**  


IntentPulse is a deterministic, standard-library Python anticipatory shopping agent that reads streaming chat or voice requests **one word at a time**, tracks five shopping constraints, estimates remaining catalogue matches without indexing product IDs locally, and commits to the right SKU at the **earliest defensible word**—with **zero wrong commits**.

---

## Why This Matters

In anticipatory commerce, the scoring rule is deliberately asymmetric:

- **Wrong early commit:** **`−1.00`** per mistake
- **Earliness reward:** **Up to `+0.60`** (scaled by remaining unheard words, earned only if the final answer is right and zero wrong commits occurred)
- **Wasted search penalty:** **`−0.02`** per search beyond the first

Speed without certainty loses points fast. IntentPulse never tries to guess the next word—it determines the exact word at which the evidence already spoken is sufficient to act safely.

---

## Verified Results (`evaluate.py`)

All development results below are reproduced directly using the official scorer on the 300-request `dev.jsonl` benchmark ([outputs/dev_results.jsonl](outputs/dev_results.jsonl), [outputs/dev_score.txt](outputs/dev_score.txt)).

| System Variant | Accuracy | Wrong Commits | Earliness | Searches / Req | Latency (mean / p95) | **Score** |
|---|---:|---:|---:|---:|---:|---:|
| Reference Baseline (`evaluate.py`) | 52.7% | 0 | 0.0% | 1.53 | — | 20.0 |
| Wait-Only (No Early Commit) | 100.0% | 0 | 0.0% | 1.00 | — | 40.0 |
| Naive Immediate Commit (No Risk Gate) | 100.0% | 21 | 16.9% | 7.68 | — | 30.1 |
| Skip Cooldown Gate ($\hat{N} \le 0.5$) | 100.0% | 12 | 10.0% | 1.12 | — | 41.7 |
| IntentPulse Zero-Waste (`MAX_WASTED_SEARCHES=0`) | 100.0% | **0** | 7.8% (1.10w) | **1.00** (0.00 wasted) | 0.58 ms / 0.99 ms | **44.7** |
| **IntentPulse Default (`agent.py`)** | **100.0%** | **0** | **8.8% (1.25w)** | **1.01** (0.01 wasted) | **0.56 ms / 0.95 ms** | **45.3** |

*Note: Scores above are on the 300-request development benchmark (`dev.jsonl`), not the hidden competition test set.*

### Per-Tag Breakdown (`dev.jsonl`, 300 Requests)

| Request Tag | Count | Accuracy | Wrong Commits | Earliness | Score |
|---|---:|---:|---:|---:|---:|
| `plain` | 177 | 1.000 | 0 | 9.0% | **45.4** |
| `correction` | 55 | 1.000 | 0 | 11.2% | **46.6** |
| `late_constraint` | 50 | 1.000 | 0 | 5.3% | **43.2** |
| `code_mixed` (Hinglish) | 25 | 1.000 | 0 | 9.8% | **45.9** |

- **Last-word filter exact match (300/300):** `category 1.00` · `colour 1.00` · `size 1.00` · `brand 1.00` · `max_price 1.00`
- **Internal synthetic regression ([benchmarks/synth_hidden.jsonl](benchmarks/synth_hidden.jsonl), 200 queries):** **Score `46.5`** vs. `9.4` baseline · `1.000` accuracy · `0` wrong commits · `10.8%` earliness (`1.45` words) · `1.00` searches/req (`0.00` wasted).
- **External blind stress checks:** `stress_paraphrase.jsonl` (300 queries): **43.7** vs. `9.0` baseline (`0.997` acc, `1.03` searches/req); `stress_unknown.jsonl` (300 queries): **27.8** vs. `13.6` baseline (`0.673` acc, **`0` wrong commits**).
- **Automated unit & jury audit suite ([tests/test_agent.py](tests/test_agent.py)):** **`18/18` PASS**.

---

## Architecture

```text
Streaming Word (chat / live voice STT)
   │
   ▼
1. Span-Indexed Incremental Slot Tracker (agent.py)
   • 5 filters: category, colour, size, brand, max_price (latest non-negated mention wins)
   • English + Hinglish ("saadhe teen hazaar", "dhai hazaar tak", "34 kamar", "kaala")
   • Negation boundaries, clause-punctuation price guards, repeated-letter & OSA typo recovery
   │
   ▼
2. System-R Marginal Cardinality Estimator (Zero Product IDs Stored)
   • Uses only per-category item counts, distinct attribute sets, and sorted price lists
   • On dev.jsonl: N̂ ≤ 0.5 ⇒ unique match 94.6% of the time (459/485 prefixes) before searching
   │
   ▼
3. Risk-Aware Stopping Gate (Fixed 0.92 Cutoff)
   • Holds on incomplete phrases ("under two..."), unsupported sizes, and repair cues ("no, change that to")
   • Mutation-gated repair lock stays armed until an existing filter actually changes
   • Clean survival cooldown confirms stability before firing a speculative search
   │
   ▼
4. Verified Search & Complete-Subset Cache (tools.search Adapter Boundary)
   • One verified catalogue lookup confirms singleton match before committing
   • Any k=25 response with <25 hits is cached as complete; later stricter filters narrow in memory at 0 search cost
   • Optional hard budget cap: MAX_WASTED_SEARCHES=0 limits each request to 1 search total
```

Deep-dive derivations, calibration metrics (5-fold OOF Brier / ECE), and full ablation details are documented in [ARCHITECTURE_NOTE.md](ARCHITECTURE_NOTE.md) and [ABSTRACT.md](ABSTRACT.md).

---

## Quick Start & Verification

Core evaluation and all unit audits require **Python 3.9+ standard library only** (`$0` API cost, `0` external dependencies):

```powershell
# 1. Run official development benchmark (300 requests) & save logs
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl

# 2. Optional zero-waste strict budget mode (1 search max per request)
$env:MAX_WASTED_SEARCHES = "0"; python evaluate.py --agent agent.py; $env:MAX_WASTED_SEARCHES = ""

# 3. Run all 18 unit, adversarial, and runtime isolation audit tests
python -m unittest discover -s tests -v

# 4. Reproduce the 5-way ablation study table on dev.jsonl
python benchmarks/run_ablations.py

# 5. Regenerate and score the 200-query internal synthetic suite
python benchmarks/stress_test.py
python evaluate.py --agent agent.py --data benchmarks/synth_hidden.jsonl
```

---

## Interactive Live Demo (`demo/`)

The optional web demo streams token-by-token input over WebSockets into `Agent(tools, strict_finish=True)` and visualizes live filter extraction, System-R match narrowing, Bayesian stability confidence, and early SKU commits.

```powershell
pip install -r demo/requirements.txt
python demo/server.py
```

Open **`http://localhost:8000`** to test live typing, microphone dictation (Web Speech API), or preset scenarios:
- **Plain Early Commit:** `"Loomsy maroon dress size M, for under two thousand as a gift"` → commits **`P0513`** at Word **6/12** (`"for"`)
- **Self-Correction:** `"I need size 7 Strydo slides in navy, within Rs. 1500, no, change that to Urbanyx for the gym"` → holds through repair and commits **`P0225`** at Word **16/19** (`"Urbanyx"`)
- **Code-Mixed Hinglish:** `"bhaiya, dikhao olive Urbanyx jacket size S dhai hazaar tak chahiye please"` → commits **`P0776`** at Word **11/12** (`"chahiye"`)

---

## Jury Compliance, Adapter Boundary & Known Limits

- **Store Isolation & Runtime Audits:** Offline `SystemRCardinalityEstimator` builds only per-category aggregate cardinalities and sorted price lists (zero `product_id`s cached). Verified via `sys.addaudithook` (`test_runtime_audit_no_dev_access`) with zero runtime reads of `dev.jsonl` or `catalogue.csv` during `observe()`/`finish()`, and isolated stdlib execution verified under `python -I`.
- **Decoupled Adapter Boundary (`no-rezolve` Round 1 Kit):** [agent.py](agent.py) depends strictly on incremental `observe(word)` tokens and the abstract `tools.search` / `tools.record_search` catalog interface backed locally by [search.py](search.py), keeping upstream STT providers and external production catalog services (such as Rezolve Labs APIs) cleanly decoupled outside this standalone submission.
- **Known Limits:** Unfamiliar out-of-vocabulary slang causes the calibrated gate to hold and defer rather than guess aggressively; once an early commit locks under causal streaming, a late contradictory revision spoken afterward remains an inherent causal bound.

---


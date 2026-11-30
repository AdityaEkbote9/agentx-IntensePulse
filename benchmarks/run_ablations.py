"""Reproduces the 5-way ablation study table directly on dev.jsonl."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import evaluate
from evaluate import BaselineAgent
from agent import Agent

with open(ROOT / "dev.jsonl", encoding="utf-8") as f:
    devs = [json.loads(line) for line in f if line.strip()]

# 1. Baseline
print("Running Variant 1: Baseline Agent...")
r_base, _ = evaluate.run(BaselineAgent, devs)
s_base = evaluate.summarise(r_base)

# 2. Wait-Only Agent (never commits or searches early; 1.00 search/req at finish)
class WaitOnlyAgent(Agent):
    def observe(self, word):
        self.words.append(word)
        filters, _ = self._extract_state(self.words)
        return {"filters": filters}

print("Running Variant 2: Wait-Only Agent (No early commit)...")
r_wait, t_wait = evaluate.run(WaitOnlyAgent, devs)
s_wait = evaluate.summarise(r_wait)
l_wait = 1000 * sum(t_wait) / len(t_wait)

# 3. Naive Immediate Commit Agent (commits whenever hits == 1, no System-R or survival gate)
class NaiveImmediateAgent(Agent):
    def observe(self, word):
        self.words.append(word)
        filters, _ = self._extract_state(self.words)
        if not self.committed_id and len(filters) >= 2:
            hits = self.tools.search(" ".join(self.words), filters, k=2)
            if len(hits) == 1:
                self.committed_id = hits[0]["product_id"]
                return {"commit": self.committed_id, "filters": filters}
        return {"filters": filters}

print("Running Variant 3: Naive Immediate Commit Agent...")
r_naive, t_naive = evaluate.run(NaiveImmediateAgent, devs)
s_naive = evaluate.summarise(r_naive)
l_naive = 1000 * sum(t_naive) / len(t_naive)

# 4. Fast-Path N_hat <= 0.5 Agent (skips survival cooldown whenever N_hat <= 0.5)
class FastPathAgent(Agent):
    def observe(self, word):
        self.words.append(word)
        t = len(self.words)
        filters, sig = self._extract_state(self.words)
        n_hat = self.estimator.estimate(filters)
        if filters != self.prev_filters:
            self.last_filter_change_at = t
            self.prev_filters = dict(filters)
        if self.committed_id is None and self._slots_ready(filters) and n_hat <= 0.5:
            f_key = tuple(sorted(filters.items()))
            if f_key not in self.probed_filter_keys and (self.max_wasted_searches is None or self.searches_used <= self.max_wasted_searches):
                self.probed_filter_keys.add(f_key)
                hits = self._run_search(self._idf_query(self.words), filters, k=2)
                if len(hits) == 1:
                    self.committed_id = hits[0]["product_id"]
                    return {"filters": filters, "commit": self.committed_id}
        self.words.pop()
        return super().observe(word)

print("Running Variant 4: Fast-Path (N_hat <= 0.5, No Cooldown)...")
r_fast, t_fast = evaluate.run(FastPathAgent, devs)
s_fast = evaluate.summarise(r_fast)
l_fast = 1000 * sum(t_fast) / len(t_fast)

# 5. Championship Agent
print("Running Variant 5: Championship Agent (System-R + Beta-Binomial EV Gate)...")
r_champ, t_champ = evaluate.run(Agent, devs)
s_champ = evaluate.summarise(r_champ)
l_champ = 1000 * sum(t_champ) / len(t_champ)

print("\n" + "="*95)
print("5-WAY SYSTEM ABLATION STUDY RESULTS (dev.jsonl, 300 requests)")
print("="*95)
print(f"{'System Variant':<48} | {'Acc':<6} | {'Wrong':<5} | {'Earliness':<10} | {'Searches':<8} | {'Latency':<7} | {'SCORE':<5}")
print("-" * 95)
l_base = 0.0
for name, s, lat in [
    ("1. Reference Baseline (evaluate.py)", s_base, l_base),
    ("2. Wait-Only (No Early Commit)", s_wait, l_wait),
    ("3. Naive Immediate Commit (No Gate)", s_naive, l_naive),
    ("4. Fast-Path (N_hat <= 0.5, Skip Cooldown)", s_fast, l_fast),
    ("5. Championship Agent (System-R + EV Gate)", s_champ, l_champ),
]:
    print(f"{name:<48} | {s['accuracy']:.3f}  | {s['wrong_commits']:<5} | {s['early_share']:<10.1%} | {s['searches']:<8.2f} | {lat:.2f} ms | {s['score']:.1f}")
print("="*95)

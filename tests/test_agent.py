import json
import sys
import time
import unittest
from pathlib import Path

from agent import Agent, parse_number_phrase
from evaluate import Tools, score_one
from search import search


class RecordingTools:
    def __init__(self):
        self.searches = 0
        self.calls = []

    def search(self, query="", filters=None, k=5):
        self.searches += 1
        hits = search(query, filters, k)
        self.calls.append((k, query, dict(filters or {}), [h["product_id"] for h in hits]))
        return hits

    def record_search(self, n=1):
        self.searches += n


def stream_text(text, strict_finish=False):
    tools = RecordingTools()
    agent = Agent(tools, strict_finish=strict_finish)
    agent.start("unit-test")
    outputs = []
    commits = []
    for idx, word in enumerate(text.split(), 1):
        out = agent.observe(word) or {}
        outputs.append((idx, word, out, dict(agent.last_signals), agent.corr_unresolved))
        if out.get("commit"):
            commits.append((idx, word, out["commit"]))
    final = agent.finish()
    last_filters = outputs[-1][2].get("filters", {}) if outputs else {}
    return agent, tools, outputs, commits, last_filters, final


class TestIntentPulseAgent(unittest.TestCase):
    def test_english_and_hinglish_numbers(self):
        self.assertEqual(parse_number_phrase(["a", "thousand"]), 1000)
        self.assertEqual(parse_number_phrase(["two", "grand"]), 2000)
        self.assertEqual(parse_number_phrase(["1500rs"]), 1500)
        self.assertEqual(parse_number_phrase(["2000inr"]), 2000)
        self.assertEqual(parse_number_phrase(["2,000/-"]), 2000)
        self.assertEqual(parse_number_phrase(["saadhe", "teen", "hazaar"]), 3500)
        self.assertEqual(parse_number_phrase(["1500", "rupaye"]), 1500)

        self.assertEqual(stream_text("Pacevo tshirt under a thousand")[4].get("max_price"), 1000)
        self.assertEqual(stream_text("Pacevo tshirt below two grand")[4].get("max_price"), 2000)
        self.assertEqual(stream_text("Pacevo tshirt under 1500rs")[4].get("max_price"), 1500)
        self.assertEqual(stream_text("Urbanyx jacket saadhe teen hazaar tak")[4].get("max_price"), 3500)
        self.assertEqual(stream_text("Pacevo hoody 1500 rupaye tak")[4].get("max_price"), 1500)
        self.assertEqual(stream_text("blue jeans below 2,000/-")[4].get("max_price"), 2000)

    def test_sizes(self):
        self.assertEqual(stream_text("kurta m size")[4].get("size"), "M")
        self.assertEqual(stream_text("kurta size m")[4].get("size"), "M")
        self.assertEqual(stream_text("sneakers 9uk")[4].get("size"), "9")
        self.assertEqual(stream_text("jeans 32 inch waist")[4].get("size"), "32")
        self.assertEqual(stream_text("shoes das number")[4].get("size"), "10")
        self.assertEqual(stream_text("hoodie 2 xl")[4].get("size"), "XXL")
        self.assertEqual(stream_text("jacket size lg")[4].get("size"), "L")

    def test_negations_and_budget_cap_guard(self):
        self.assertEqual(stream_text("I want not jacket")[4], {})
        self.assertEqual(stream_text("I want not really black running shoes")[4], {"category": "running shoes"})
        self.assertEqual(
            stream_text("black kurta other than Tanaro")[4],
            {"category": "kurtas", "colour": "black"},
        )
        f_cap = stream_text("Pacevo black tshirt price cap 1500")[4]
        self.assertEqual(f_cap.get("category"), "t-shirts")
        self.assertEqual(f_cap.get("max_price"), 1500)
        self.assertNotIn("category", stream_text("price cap 1500")[4])

    def test_unresolved_correction_lock_and_repair_resolution(self):
        agent, _, outputs, commits, _, _ = stream_text("jacket in brown, I mean in flimp, by Urbanyx please")
        self.assertEqual(commits, [])
        self.assertTrue(agent.corr_unresolved)
        self.assertAlmostEqual(outputs[-1][2]["confidence"], 0.05)

        # Resolved overwrite clears lock and commits safely to P0225
        agent2, tools2, _, commits2, _, final2 = stream_text(
            "I need size 7 Strydo slides in navy, within Rs. 1500, no, change that to Urbanyx for the gym",
            strict_finish=True,
        )
        self.assertFalse(agent2.corr_unresolved)
        self.assertEqual(commits2, [(16, "Urbanyx", "P0225")])
        self.assertEqual(final2, "P0225")
        self.assertEqual(tools2.searches, 1)

        # Ambiguous prefix holds until clarified
        _, _, outputs3, _, _, _ = stream_text("Northweft black denim")
        self.assertTrue(outputs3[-1][3]["in_incomplete"])

    def test_split_brand_fuzzy_recovery(self):
        self.assertEqual(stream_text("zen trail backpack")[4].get("brand"), "Zentrail")
        self.assertEqual(stream_text("urbanix jacket")[4].get("brand"), "Urbanyx")
        self.assertEqual(stream_text("loom see dress")[4].get("brand"), "Loomsy")
        self.assertEqual(stream_text("kesar loom kurta")[4].get("brand"), "Kesar Loom")
        self.assertIsNone(stream_text("backpack without zen trail")[4].get("brand"))

    def test_strict_finish_and_subset_cache(self):
        _, _, _, commits, last_f, final = stream_text(
            "muje kurta chaiye m size , 500 tak black color",
            strict_finish=True,
        )
        self.assertEqual(last_f, {"category": "kurtas", "colour": "black", "max_price": 500, "size": "M"})
        self.assertEqual(commits, [])
        self.assertIsNone(final)

        # Never drop category even under strict_finish=False
        _, _, _, _, _, rel_fin = stream_text("muje black kurta chaiye m size please", strict_finish=False)
        rel_prod = next(p for p in search("", {}, k=2000) if p["product_id"] == rel_fin)
        self.assertEqual(rel_prod["category"], "kurtas")

        # Complete-result subset cache: looser k=25 (<25 hits) serves stricter subset without extra search
        tools = RecordingTools()
        ag = Agent(tools, strict_finish=True)
        ag.start("cache")
        h1 = ag._run_search("maroon dress", {"category": "dresses", "colour": "maroon", "brand": "Loomsy"}, k=25)
        self.assertLess(len(h1), 25)
        self.assertEqual(tools.searches, 1)
        h2 = ag._run_search("maroon dress M", {"category": "dresses", "colour": "maroon", "brand": "Loomsy", "size": "M"}, k=5)
        self.assertEqual(tools.searches, 1)
        self.assertEqual([x["product_id"] for x in h2], ["P0513"])

    def test_dev_fixtures_end_to_end(self):
        dev_path = Path(__file__).resolve().parent.parent / "dev.jsonl"
        by_id = {obj["id"]: obj for obj in (json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip())}

        for req_id in ("dev-0001", "dev-0216"):
            req = by_id[req_id]
            tools = Tools()
            agent = Agent(tools)
            agent.start(req["id"])
            commits, current, reported = [], None, None
            for t, word in enumerate(req["words"], 1):
                out = agent.observe(word) or {}
                if out.get("commit") and out["commit"] != current:
                    current = out["commit"]
                    commits.append((t, current))
                if out.get("filters") is not None:
                    reported = out["filters"]
            final = agent.finish() or current
            res = score_one(req, commits, final, tools.searches, reported)
            self.assertTrue(res["correct"], f"{req_id}: {res}")
            self.assertEqual(res["wrong_commits"], 0, f"{req_id}: {res}")
            self.assertGreater(res["early_words"], 0, f"{req_id}: {res}")
            self.assertLessEqual(res["searches"], 1, f"{req_id}: {res}")

    def test_glued_and_unresolved_sizes(self):
        self.assertEqual(stream_text("running shoes UK10")[4].get("size"), "10")
        self.assertEqual(stream_text("sneakers size9")[4].get("size"), "9")
        self.assertEqual(stream_text("sneakers sz10")[4].get("size"), "10")
        self.assertEqual(stream_text("jeans w32")[4].get("size"), "32")
        self.assertEqual(stream_text("running shoes size, nine")[4].get("size"), "9")
        self.assertEqual(stream_text("running shoes under, 1500")[4].get("max_price"), 1500)

        # Common English word "short" must not fuzzy-match "shirts"
        self.assertNotIn("category", stream_text("Pacevo black short")[4])
        self.assertEqual(stream_text("short")[4], {})

        # Unsupported sizes hold early commit (p_safe = 0.05)
        for bad_q in (
            "Pacevo black running shoes size 10.5 please",
            "Pacevo black running shoes size 14 please",
            "Pacevo navy tshirt size 4xl please",
            "Pacevo navy tshirt size xxs please",
        ):
            agent, _, outputs, commits, _, _ = stream_text(bad_q, strict_finish=True)
            self.assertEqual(commits, [], bad_q)
            self.assertTrue(agent.last_signals.get("unresolved_constraint"), bad_q)
            self.assertAlmostEqual(outputs[-1][2]["confidence"], 0.05)

    def test_strict_causality_and_determinism(self):
        dev_path = Path(__file__).resolve().parent.parent / "dev.jsonl"
        reqs = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()][:15]

        for req in reqs:
            words = req["words"]

            def run_once(prefix):
                ag = Agent(Tools())
                ag.start(req["id"])
                outs = [ag.observe(w) for w in prefix]
                fin = ag.finish()
                return outs, fin

            outs_1, fin_1 = run_once(words)
            outs_2, fin_2 = run_once(words)
            self.assertEqual(outs_1, outs_2, req["id"])
            self.assertEqual(fin_1, fin_2, req["id"])

            # Strict causality: fresh run on every proper prefix words[:t] produces identical step-t output
            for t in range(1, len(words) + 1):
                ag_p = Agent(Tools())
                ag_p.start(f"{req['id']}-p{t}")
                prefix_outs = [ag_p.observe(w) for w in words[:t]]
                self.assertEqual(prefix_outs[-1], outs_1[t - 1], f"{req['id']} prefix {t}")

    def test_metamorphic_and_hostile_inputs(self):
        dev_path = Path(__file__).resolve().parent.parent / "dev.jsonl"
        reqs = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()][:30]

        for req in reqs:
            variants = [
                [w.upper() for w in req["words"]],
                [w.lower() for w in req["words"]],
                req["words"] + ["please", "thanks"],
            ]
            for idx_v, v_words in enumerate(variants):
                tools = Tools()
                ag = Agent(tools)
                ag.start(f"{req['id']}-v{idx_v}")
                commits, current, reported = [], None, None
                for t, w in enumerate(v_words, 1):
                    out = ag.observe(w) or {}
                    if out.get("commit") and out["commit"] != current:
                        current = out["commit"]
                        commits.append((t, current))
                    if out.get("filters") is not None:
                        reported = out["filters"]
                final = ag.finish() or current
                res = score_one(
                    dict(req, words=v_words), commits, final, tools.searches, reported
                )
                self.assertEqual(res["wrong_commits"], 0, f"{req['id']} v{idx_v}: {res}")

        # Hostile inputs must never raise exceptions
        hostile_cases = [
            [""],
            ["मुझे", "काला", "जूता", "चाहिए"],
            ["👟🔥", "👞"],
            ["x" * 20000],
            ["under", "9" * 400],
            ["size", "9" * 400],
            ["9" * 400],
        ]
        for tokens in hostile_cases:
            ag = Agent(Tools(), strict_finish=True)
            ag.start("hostile")
            for tok in tokens:
                out = ag.observe(tok)
                self.assertIsInstance(out, dict)
            _ = ag.finish()

    def test_runtime_audit_no_dev_access(self):
        dev_path = Path(__file__).resolve().parent.parent / "dev.jsonl"
        reqs = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()][:10]
        # Warm search index once so search.py itself doesn't lazy-load on first query
        search("black running shoes", {}, k=1)

        audit_state = {"mode": None, "dev_opens": [], "stream_catalogue_opens": []}

        if not getattr(sys, "_intentpulse_audit_installed", False):
            sys._intentpulse_audit_state = audit_state
            def _dispatch(ev, ar):
                st = getattr(sys, "_intentpulse_audit_state", None)
                if st and ev == "open" and st["mode"] and ar:
                    p = str(ar[0]).lower()
                    if "dev.jsonl" in p:
                        st["dev_opens"].append((st["mode"], p))
                    if st["mode"] == "stream" and "catalogue.csv" in p:
                        st["stream_catalogue_opens"].append(p)
            sys.addaudithook(_dispatch)
            sys._intentpulse_audit_installed = True
        else:
            sys._intentpulse_audit_state = audit_state

        try:
            audit_state["mode"] = "init"
            ag = Agent(Tools())
            audit_state["mode"] = "stream"
            for req in reqs:
                ag.start(req["id"])
                for w in req["words"]:
                    ag.observe(w)
                ag.finish()
        finally:
            audit_state["mode"] = None

        self.assertEqual(audit_state["dev_opens"], [])
        self.assertEqual(audit_state["stream_catalogue_opens"], [])

    def test_dev_extra_tough_cases(self):
        cases = [
            ("black Pacevo's kurta", {"brand": "Pacevo", "category": "kurtas", "colour": "black"}),
            ("blue (Pacevo) shirt", {"brand": "Pacevo", "category": "shirts", "colour": "blue"}),
            ("maroon.. sorry beige.. dress", {"colour": "beige", "category": "dresses"}),
            ("black Paceco shirt", {"brand": "Pacevo", "category": "shirts", "colour": "black"}),
            ("red derss", {"category": "dresses", "colour": "red"}),
            ("navy Northwefft jacket", {"brand": "Northweft", "category": "jackets", "colour": "navy"}),
            ("white kutra", {"category": "kurtas", "colour": "white"}),
            ("running shoes 1k budget", {"category": "running shoes", "max_price": 1000}),
            ("hoodies around 1700 tops", {"category": "hoodies", "max_price": 1700}),
            ("jeans not exceeding 1000", {"category": "jeans", "max_price": 1000}),
            ("caps i can spend 900", {"category": "caps", "max_price": 900}),
            ("backpack for 1800/-", {"category": "backpacks", "max_price": 1800}),
            ("sneakers under 3600, no make it 2600", {"category": "sneakers", "max_price": 2600}),
            ("t-shirt under 1700. correction: 1200", {"category": "t-shirts", "max_price": 1200}),
            ("sneakers size 8 wait 7 under 1400", {"category": "sneakers", "size": "7", "max_price": 1400}),
            ("jackets size 7, actually make that 9", {"category": "jackets", "size": "9"}),
            ("black smartwatch under 2000", {"category": "watches", "colour": "black", "max_price": 2000}),
        ]
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                _, _, _, _, last_filters, _ = stream_text(phrase)
                for k, v in expected.items():
                    self.assertEqual(last_filters.get(k), v, f"{phrase!r} -> {last_filters!r}")

    def test_hostile_tokens_extended(self):
        # Numeric rejections and leading-zero parsing
        for bad in (["-9"], ["-500"], ["1e5"], ["NaN"], ["nan"], ["inf"], ["-inf"], ["9" * 400]):
            self.assertIsNone(parse_number_phrase(bad), f"Expected None for {bad!r}")
        self.assertEqual(parse_number_phrase(["009"]), 9)
        self.assertEqual(parse_number_phrase(["002000"]), 2000)

        # Control chars, zero-width marks, SQL-like, blanks, non-ASCII, huge tokens
        hostile_tokens = [
            "",
            "   ",
            "\x01\x1f",
            "\x00black",
            "\u200bPacevo\ufeff",
            "\u200fshirts",
            "'; DROP TABLE products;--",
            "कुर्ता",
            "👟🔥",
            "x" * 20000,
            "9" * 400,
            "size",
            "009",
            "under",
            "002000",
        ]
        tools = RecordingTools()
        ag = Agent(tools)
        ag.start("hostile-ext")
        last_out = None
        for tok in hostile_tokens:
            last_out = ag.observe(tok)
            self.assertIsInstance(last_out, dict)
            self.assertIn("filters", last_out)
        filters = last_out["filters"]
        self.assertEqual(filters.get("colour"), "black")
        self.assertEqual(filters.get("brand"), "Pacevo")
        self.assertEqual(filters.get("category"), "shirts")
        self.assertEqual(filters.get("size"), "9")
        self.assertEqual(filters.get("max_price"), 2000)
        # Ensure negative / scientific / NaN tokens don't become budgets or sizes
        _, _, _, _, neg_filters, _ = stream_text("shirts under -500 1e5 NaN inf")
        self.assertNotIn("max_price", neg_filters)
        self.assertNotIn("size", neg_filters)
        res = ag.finish()
        self.assertTrue(res is None or isinstance(res, str))

    def test_protocol_and_long_stream_performance(self):
        # 1. observe() without prior start() succeeds cleanly
        ag = Agent(Tools())
        out = ag.observe("black")
        self.assertIsInstance(out, dict)
        self.assertEqual(out["filters"].get("colour"), "black")
        ag.observe("kurtas")
        ag.observe("size")
        ag.observe("M")
        first_res = ag.finish()
        self.assertIsNotNone(first_res)

        # 2. Idempotent finish(): 2nd finish() returns identical product with 0 extra searches
        tools = RecordingTools()
        ag2 = Agent(tools)
        ag2.start("idem-1")
        for w in "black Pacevo running shoes size 9 under 2500".split():
            ag2.observe(w)
        s_before = tools.searches
        p1 = ag2.finish()
        s_after_first = tools.searches
        p2 = ag2.finish()
        s_after_second = tools.searches
        self.assertEqual(p1, p2)
        self.assertGreaterEqual(s_after_first, s_before)
        self.assertEqual(s_after_second, s_after_first)

        # 3. Back-to-back requests never leak filters or repair state
        ag3 = Agent(RecordingTools())
        ag3.start("req-a")
        for w in "brown jacket wait make it olive by Northweft size L under 3000".split():
            ag3.observe(w)
        ag3.finish()

        ag3.start("req-b")
        out_b = ag3.observe("caps")
        self.assertEqual(out_b["filters"], {"category": "caps"})
        self.assertFalse(ag3.corr_unresolved)
        self.assertIsNone(ag3.committed_id)
        ag3.finish()

        # 4. 4,000-word stream latency guard (< 2.0s) and exact recovery in finish()
        ag4 = Agent(Tools())
        filler = ["umm", "like", "looking", "for", "something", "nice", "today", "please"] * 500
        words = ["beige", "kurtas", "by", "Tanaro", "size", "L", "under", "1500"] + filler
        self.assertGreaterEqual(len(words), 4000)
        t0 = time.perf_counter()
        ag4.start("long-4k")
        for w in words[:4000]:
            ag4.observe(w)
        final_4k = ag4.finish()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0, f"4,000-word stream took {elapsed:.3f}s")
        self.assertEqual(final_4k, "P0547")

    def test_english_half_kamar_and_budget_cues(self):
        # Direct number-phrase parsing checks
        self.assertEqual(parse_number_phrase(["six", "k"]), 6000)
        self.assertEqual(parse_number_phrase(["three", "k"]), 3000)
        self.assertEqual(parse_number_phrase(["₹3k"]), 3000)
        self.assertEqual(parse_number_phrase(["one", "and", "a", "half", "thousand"]), 1500)
        self.assertEqual(parse_number_phrase(["two", "and", "a", "half", "k"]), 2500)
        self.assertEqual(parse_number_phrase(["three", "and", "a", "half", "k"]), 3500)
        self.assertIsNone(parse_number_phrase(["k"]))

        cases = [
            ("jackets under three and a half k", {"category": "jackets", "max_price": 3500}),
            ("hoodies one and a half thousand max", {"category": "hoodies", "max_price": 1500}),
            ("watches under six k", {"category": "watches", "max_price": 6000}),
            ("shirts ₹3k max", {"category": "shirts", "max_price": 3000}),
            ("jeans 34 kamar", {"category": "jeans", "size": "34"}),
            ("jeans kamar 32", {"category": "jeans", "size": "32"}),
            ("price cap 1200 shirts", {"category": "shirts", "max_price": 1200}),
            ("budget cap 1500 hoodies", {"category": "hoodies", "max_price": 1500}),
            ("jeans nothing over 1.5k", {"category": "jeans", "max_price": 1500}),
            ("sneakers budget around 2500", {"category": "sneakers", "max_price": 2500}),
            ("kurtas budget is around 2000", {"category": "kurtas", "max_price": 2000}),
            ("jackets three k limit", {"category": "jackets", "max_price": 3000}),
            ("hoodies two thousand limit", {"category": "hoodies", "max_price": 2000}),
        ]
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                _, _, _, _, last_filters, _ = stream_text(phrase)
                for k, v in expected.items():
                    self.assertEqual(last_filters.get(k), v, f"{phrase!r} -> {last_filters!r}")
                if "cap" in phrase:
                    self.assertNotEqual(last_filters.get("category"), "caps")

        # Ensure incomplete holds prevent premature commit mid-"nothing over"
        _, _, outs, commits, filters_done, _ = stream_text("black jeans size 32 nothing over 1.5k")
        self.assertEqual(filters_done.get("max_price"), 1500)
        self.assertTrue(all(idx >= 6 for idx, _ in commits), f"Early commit before budget finished: {commits!r}")
        self.assertTrue(outs[5][3]["in_incomplete"])  # right on "over" in "nothing over"

    def test_blind_surface_synonyms_and_repairs(self):
        cases = [
            ("navyblue kurta set", {"colour": "navy", "category": "kurtas"}),
            ("navy-blue ethnic kurta", {"colour": "navy", "category": "kurtas"}),
            ("olive-green hooded top", {"colour": "olive", "category": "hoodies"}),
            ("oxblood analog watch", {"colour": "maroon", "category": "watches"}),
            ("biscuit tee shirt", {"colour": "beige", "category": "t-shirts"}),
            ("oatmeal round neck tee", {"colour": "beige", "category": "t-shirts"}),
            ("lemon training shoes", {"colour": "yellow", "category": "running shoes"}),
            ("silvery over-ear headphones", {"colour": "silver", "category": "headphones"}),
            ("jackets within a budget of 2500", {"category": "jackets", "max_price": 2500}),
            ("running shoes six UK", {"category": "running shoes", "size": "6"}),
            ("running shoes seven UK", {"category": "running shoes", "size": "7"}),
            ("running shoes eight UK", {"category": "running shoes", "size": "8"}),
            ("running shoes nine UK", {"category": "running shoes", "size": "9"}),
            ("running shoes ten UK", {"category": "running shoes", "size": "10"}),
            ("running shoes eleven UK", {"category": "running shoes", "size": "11"}),
            ("sandals chhe number", {"category": "sandals", "size": "6"}),
            ("sandals saat number", {"category": "sandals", "size": "7"}),
            ("sandals aath number", {"category": "sandals", "size": "8"}),
            ("sandals nau number", {"category": "sandals", "size": "9"}),
            ("black shirts whoops navy", {"category": "shirts", "colour": "navy"}),
            ("red hoodies my mistake olive", {"category": "hoodies", "colour": "olive"}),
            ("kurtas size M galti ho gayi L", {"category": "kurtas", "size": "L"}),
        ]
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                _, _, _, _, last_filters, _ = stream_text(phrase)
                for k, v in expected.items():
                    self.assertEqual(last_filters.get(k), v, f"{phrase!r} -> {last_filters!r}")

    def test_stress_paraphrase_surface_fixes(self):
        self.assertEqual(parse_number_phrase(["1", "thousand"]), 1000)
        self.assertEqual(parse_number_phrase(["2", "thousand"]), 2000)
        self.assertEqual(parse_number_phrase(["3", "thousand"]), 3000)
        self.assertEqual(parse_number_phrase(["15", "hundred"]), 1500)
        self.assertIsNone(parse_number_phrase(["2", "500"]))

        cases = [
            ("t-shirt extra-large", {"category": "t-shirts", "size": "XL"}),
            ("shirt xx-large", {"category": "shirts", "size": "XXL"}),
            ("hoodie double extra large", {"category": "hoodies", "size": "XXL"}),
            ("dress x-small", {"category": "dresses", "size": "XS"}),
            ("jacket med size", {"category": "jackets", "size": "M"}),
            ("jacket midnight blue", {"category": "jackets", "colour": "navy"}),
            ("sandals army green", {"category": "sandals", "colour": "olive"}),
            ("sandals military green", {"category": "sandals", "colour": "olive"}),
            ("wallet cognac", {"category": "wallets", "colour": "tan"}),
            ("jogging sneakers black size 9", {"category": "running shoes", "colour": "black", "size": "9"}),
            ("backpack max 2 thousand", {"category": "backpacks", "max_price": 2000}),
            ("sneakers under 15 hundred", {"category": "sneakers", "max_price": 1500}),
        ]
        for phrase, expected in cases:
            with self.subTest(phrase=phrase):
                _, _, _, _, last_filters, _ = stream_text(phrase)
                for k, v in expected.items():
                    self.assertEqual(last_filters.get(k), v, f"{phrase!r} -> {last_filters!r}")

    def test_tunable_wasted_search_limit(self):
        import os

        dev_path = Path(__file__).resolve().parent.parent / "dev.jsonl"
        all_reqs = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        plain = [r for r in all_reqs if not r.get("tags")][:10]
        corr = [r for r in all_reqs if "correction" in r.get("tags", [])][:10]
        late = [r for r in all_reqs if "late_constraint" in r.get("tags", [])][:10]
        slice_30 = plain + corr + late
        self.assertEqual(len(slice_30), 30)

        tools = RecordingTools()
        ag = Agent(tools, max_wasted_searches=0)
        self.assertEqual(ag.max_wasted_searches, 0)
        for req in slice_30:
            before = tools.searches
            ag.start(req["id"])
            for w in req["words"]:
                out = ag.observe(w) or {}
                if "commit" in out:
                    self.assertEqual(out["commit"], req["target"])
            final = ag.finish()
            used = tools.searches - before
            self.assertLessEqual(used, 1, f"{req['id']} used {used} searches (> 1)")
            self.assertEqual(final, req["target"], f"{req['id']} missed target under max_wasted_searches=0")

        # Also verify MAX_WASTED_SEARCHES env var override and default None (uncapped)
        prev_env = os.environ.get("MAX_WASTED_SEARCHES")
        try:
            os.environ["MAX_WASTED_SEARCHES"] = "0"
            ag_env = Agent(RecordingTools())
            self.assertEqual(ag_env.max_wasted_searches, 0)
            os.environ.pop("MAX_WASTED_SEARCHES", None)
            ag_default = Agent(RecordingTools())
            self.assertIsNone(ag_default.max_wasted_searches)
        finally:
            if prev_env is None:
                os.environ.pop("MAX_WASTED_SEARCHES", None)
            else:
                os.environ["MAX_WASTED_SEARCHES"] = prev_env


if __name__ == "__main__":
    unittest.main()

"""Anticipatory Commerce Agent (IntentPulse V3.1) — IIT Bombay Techfest AgentX.

Architecture:
1. Span-Indexed Incremental Slot Tracker with Strict Negation Boundaries & Typo Recovery
2. System-R Marginal Cardinality Estimator (database selectivity optimizer, zero product_id storage)
3. Calibrated Bayesian Expected-Value (EV) Stopping Gate with Punctuation-Safe Survival Clock
4. Monotonic Singleton Cache + IDF Query Refinement + Tunable Search Budget Controller

Usage:
    python evaluate.py --agent agent.py --log outputs/dev_results.jsonl
"""
import math
import os
import re
from collections import Counter, defaultdict
from search import load_catalogue

CATEGORY_SYNONYMS = {
    # running shoes
    "running shoes": "running shoes", "running shoe": "running shoes",
    "running sneakers": "running shoes", "running sneaker": "running shoes",
    "jogging sneakers": "running shoes", "jogging sneaker": "running shoes",
    "joggingshoes": "running shoes", "runnig": "running shoes",
    "runners": "running shoes", "runner": "running shoes", "racers": "running shoes",
    "jogging shoes": "running shoes", "jogging shoe": "running shoes",
    "trainers": "running shoes", "trainer": "running shoes",
    "sports shoes": "running shoes", "sport shoes": "running shoes",
    "athletic shoes": "running shoes", "marathon shoes": "running shoes",
    "training shoes": "running shoes",
    # sneakers
    "casual sneakers": "sneakers", "casual sneaker": "sneakers",
    "trainers-casual": "sneakers", "trainers casual": "sneakers",
    "casual shoes": "sneakers", "casual shoe": "sneakers",
    "canvas shoes": "sneakers", "lifestyle shoes": "sneakers", "plimsolls": "sneakers",
    "sneakers": "sneakers", "sneaker": "sneakers", "snkrs": "sneakers",
    "kicks": "sneakers", "streetwear shoes": "sneakers", "everyday shoes": "sneakers",
    # sandals
    "sandals": "sandals", "sandal": "sandals", "sandaal": "sandals",
    "slides": "sandals", "slide": "sandals",
    "floaters": "sandals", "floater": "sandals",
    "flip flops": "sandals", "flip-flops": "sandals",
    "slippers": "sandals", "slipper": "sandals",
    "chappal": "sandals", "chappals": "sandals", "chappalein": "sandals",
    "sliders": "sandals",
    # t-shirts
    "t-shirts": "t-shirts", "t-shirt": "t-shirts",
    "t shirts": "t-shirts", "t shirt": "t-shirts",
    "tshirts": "t-shirts", "tshirt": "t-shirts",
    "tshirtt": "t-shirts", "tishirt": "t-shirts",
    "tees-shirt": "t-shirts", "tee-shirt": "t-shirts",
    "tees": "t-shirts", "tee": "t-shirts", "polo": "t-shirts", "crewneck": "t-shirts",
    "round neck tee": "t-shirts", "tee shirt": "t-shirts",
    # shirts
    "casual shirts": "shirts", "casual shirt": "shirts",
    "formal shirts": "shirts", "formal shirt": "shirts",
    "button down": "shirts", "button-down": "shirts",
    "button up": "shirts", "button-up": "shirts",
    "denim shirt": "shirts", "linen shirt": "shirts", "check shirt": "shirts",
    "oxford shirt": "shirts", "shirts": "shirts", "shirt": "shirts",
    "shurt": "shirts", "kameez": "shirts",
    # jeans
    "pair of jeans": "jeans", "pair of denims": "jeans",
    "jeans": "jeans", "jean": "jeans", "jins": "jeans",
    "denims": "jeans", "denim": "jeans", "denim pants": "jeans",
    # dresses
    "dresses": "dresses", "dress": "dresses", "drss": "dresses", "gown": "dresses",
    "one piece": "dresses", "onepiece": "dresses", "one-piece": "dresses",
    "midi dress": "dresses", "maxi dress": "dresses",
    "wrap dress": "dresses", "party dress": "dresses", "sundress": "dresses",
    "frock": "dresses", "maxi": "dresses", "midi": "dresses",
    # kurtas
    "kurtas": "kurtas", "kurta": "kurtas", "kurtha": "kurtas", "kurthas": "kurtas",
    "kurtis": "kurtas", "kurti": "kurtas", "kurty": "kurtas", "kurtaz": "kurtas",
    "ethnic top": "kurtas", "kurta set": "kurtas", "kurta-set": "kurtas",
    "kurtha set": "kurtas", "kurtha-set": "kurtas", "ethnic kurta": "kurtas",
    # hoodies
    "hooded sweatshirts": "hoodies", "hooded sweatshirt": "hoodies",
    "hoodies": "hoodies", "hoodie": "hoodies", "hoddie": "hoodies",
    "hoody": "hoodies", "hoodys": "hoodies", "hoodey": "hoodies",
    "sweatshirts": "hoodies", "sweatshirt": "hoodies", "pullover": "hoodies",
    "hooded top": "hoodies", "hooded-top": "hoodies",
    # jackets
    "jackets": "jackets", "jacket": "jackets", "jakit": "jackets",
    "denim jacket": "jackets", "raincoat": "jackets", "rain jacket": "jackets", "puffer jacket": "jackets",
    "windbreaker": "jackets", "windcheater": "jackets", "puffer": "jackets",
    "bomber": "jackets", "coat": "jackets", "parka": "jackets", "anorak": "jackets",
    # track pants
    "track pants": "track pants", "track pant": "track pants",
    "trackpants": "track pants", "trackpant": "track pants", "trackpantz": "track pants",
    "joggers": "track pants", "jogger": "track pants",
    "sweatpants": "track pants", "sweat pants": "track pants", "lowers": "track pants", "lower": "track pants",
    "track bottoms": "track pants", "pajamas": "track pants", "pyjamas": "track pants", "pyjama": "track pants",
    "pajama pants": "track pants", "pajama-pants": "track pants",
    "trackies": "track pants", "trackers": "track pants",
    # backpacks
    "backpacks": "backpacks", "backpack": "backpacks", "bakpack": "backpacks",
    "bag packs": "backpacks", "bag pack": "backpacks", "bagpack": "backpacks",
    "rucksacks": "backpacks", "rucksack": "backpacks", "rucsack": "backpacks", "haversack": "backpacks",
    "daypacks": "backpacks", "daypack": "backpacks",
    "school bag": "backpacks", "laptop bag": "backpacks", "knapsack": "backpacks",
    "basta": "backpacks", "bastaa": "backpacks",
    # caps
    "trucker cap": "caps", "sports cap": "caps",
    "baseball cap": "caps", "ballcap": "caps", "ball cap": "caps",
    "caps": "caps", "cap": "caps", "cappie": "caps", "snapback": "caps",
    "hat": "caps", "hats": "caps", "topi": "caps", "topee": "caps",
    # headphones
    "wireless headphones": "headphones", "gaming headset": "headphones",
    "headphones": "headphones", "headphone": "headphones", "headphns": "headphones",
    "headsets": "headphones", "headset": "headphones",
    "earphones": "headphones", "earphone": "headphones", "ear phones": "headphones",
    "earbuds": "headphones", "airpods": "headphones", "neckband": "headphones",
    "over-ear headphones": "headphones", "over-ear": "headphones",
    # watches
    "wrist watches": "watches", "wrist watch": "watches",
    "wristwatches": "watches", "wristwatch": "watches",
    "smartwatch": "watches", "smart watch": "watches", "analog watch": "watches",
    "watches": "watches", "watch": "watches", "wach": "watches",
    "timepiece": "watches", "chronograph": "watches", "ghadi": "watches", "ghari": "watches",
    # wallets
    "wallets": "wallets", "wallet": "wallets", "purse": "wallets",
    "bifold": "wallets", "trifold": "wallets",
    "billfold": "wallets", "cardholder": "wallets", "card holder": "wallets", "batua": "wallets",
}

COLOUR_SYNONYMS = {
    "navy blue": "navy", "navyblue": "navy", "navy-blue": "navy",
    "dark blue": "navy", "midnight blue": "navy",
    "dark navy": "navy", "dark-navy": "navy", "navy": "navy", "navi": "navy", "neavy": "navy",
    "olive green": "olive", "olive-green": "olive", "mehendi": "olive",
    "army green": "olive", "army-green": "olive", "armygreen": "olive",
    "military green": "olive", "jaitooni": "olive", "zaitooni": "olive",
    "olive": "olive", "olve": "olive",
    "grey": "grey", "gray": "grey", "ash": "grey", "charcoal": "grey", "slate": "grey",
    "surmai": "grey", "gunmetal": "grey", "saleti": "grey", "sleti": "grey",
    "dhusar": "grey", "steel": "grey",
    "golden": "gold", "gold": "gold", "sunehra": "gold", "gilded": "gold",
    "black": "black", "kaala": "black", "kala": "black", "kaali": "black", "kali": "black",
    "kaale": "black", "kaalu": "black", "jet black": "black", "jet-black": "black",
    "jetblack": "black", "noir": "black",
    "white": "white", "whte": "white", "safed": "white", "safaid": "white", "sufaid": "white",
    "ivory": "white", "off white": "white", "off-white": "white",
    "dhavala": "white", "snowy": "white", "pearl": "white",
    "red": "red", "laal": "red", "lal": "red", "laalrang": "red",
    "crimson": "red", "scarlet": "red", "rouge": "red", "ruby": "red", "reddy": "red",
    "blue": "blue", "neela": "blue", "nila": "blue", "neeli": "blue",
    "asmani": "blue", "aasmani": "blue", "sky blue": "blue", "royal blue": "blue",
    "sapphire": "blue", "bluey": "blue", "bloo": "blue",
    "green": "green", "hara": "green", "hari": "green", "emerald": "green",
    "sabz": "green", "dhani": "green", "jade": "green",
    "yellow": "yellow", "peela": "yellow", "pila": "yellow", "peeli": "yellow",
    "mustard": "yellow", "lemon": "yellow", "haldi": "yellow", "canary": "yellow", "yeller": "yellow",
    "pink": "pink", "gulabi": "pink", "gulaabi": "pink", "rose": "pink",
    "blush": "pink", "baby pink": "pink", "rani": "pink", "magenta": "pink", "pinck": "pink",
    "brown": "brown", "bhura": "brown", "bhoora": "brown", "bhuri": "brown",
    "chocolate": "brown", "chocolaty": "brown", "coffee": "brown", "walnut": "brown", "kathai": "brown",
    "maroon": "maroon", "burgundy": "maroon", "burgandy": "maroon", "wine": "maroon",
    "mehroon": "maroon", "oxblood": "maroon", "merlot": "maroon",
    "beige": "beige", "baige": "beige", "cream": "beige", "cream-ish": "beige",
    "khaki": "beige", "badami": "beige", "sand": "beige", "nude": "beige",
    "biscuit": "beige", "oatmeal": "beige", "ecru": "beige",
    "silver": "silver", "silvery": "silver", "silverish": "silver", "chandi": "silver",
    "tan": "tan", "camel": "tan", "cognac": "tan", "tawny": "tan",
}

SMALL_NUMS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "fivee": 5,
    "six": 6, "seven": 7, "sevven": 7, "eight": 8, "eihgt": 8, "nine": 9, "ninee": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "fiveteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "twenty": 20, "thirty": 30, "forty": 40, "fortyy": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnis": 19, "bees": 20, "pachis": 25, "tees": 30, "chalis": 40, "pachas": 50,
}

SORTED_CATS = sorted(CATEGORY_SYNONYMS.keys(), key=len, reverse=True)
SORTED_COLS = sorted(COLOUR_SYNONYMS.keys(), key=len, reverse=True)
SINGLE_WORD_CATS = {k: v for k, v in CATEGORY_SYNONYMS.items() if " " not in k and len(k) >= 5}
SINGLE_WORD_COLS = {k: v for k, v in COLOUR_SYNONYMS.items() if " " not in k and len(k) >= 4}

REPAIR_WORDS = {
    "oops", "whoops", "sorry", "sowwy", "no", "change", "wait", "meant", "mean",
    "actually", "acshually", "make", "rather", "nahi", "matlab", "mtlb", "ruko",
    "instead", "never", "scratch", "forget", "strike", "i", "or", "arey",
    "galti", "mistake", "nah", "nope", "balki", "galat", "correction",
    "meaning", "rehnedo", "maaf",
}
UNIT_SUFFIXES = {
    "uk", "size", "waist", "kamar", "brand", "rupees", "rupee", "rupaye",
    "rupiyaa", "rupeez", "rps", "bucks", "rs", "ka", "wala", "number",
    "uh", "um", "hmm", "like",
}
INCOMPLETE_LEADERS = {
    "under", "undder", "below", "beloww", "bilow", "bneath", "within", "witin", "withinn",
    "max", "maxm", "maximum", "maximun", "budget", "bajat", "budgget",
    "than", "to", "upto", "uptoo", "till", "tilll", "rs", "₹",
    "spend", "spending", "exceeding", "limit", "half",
    "size", "uk", "waist", "kamar", "in", "by", "from", "only", "extra", "xtra", "xtraa", "exta", "double", "duble", "dobule",
    "navy", "olive", "casual", "running", "hooded", "track", "bag", "wrist",
    "saadhe", "dhai", "dedh", "sava", "paune", "and", "also", "oh", "aur",
    "less", "not", "more", "up", "one", "of",
    "denim", "button", "sports", "sport", "bomber", "puffer", "rain", "midi",
    "maxi", "party", "linen", "oxford",
}
STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "have", "need", "want", "show",
    "find", "looking", "please", "thanks", "thank", "shukriya", "dhanyavaad",
    "under", "below", "within", "budget", "about", "around", "from", "only",
    "size", "brand", "chahiye", "chaiye", "milega", "milegi", "dikhao", "dikhana",
    "mujhe", "mere", "liye", "aapke", "paas", "bhaiya", "yaar", "yaaro", "dost",
    "wedding", "office", "brother", "sister", "college", "travel", "flashy",
    "nothing", "week", "gift", "actually", "sorry", "meant", "change", "instead",
    "medium", "small", "large", "extra", "double", "waist", "kamar", "number",
    "rupees", "rupee", "rupaye", "rupiyaa", "rupeez", "rps", "bucks",
    "without", "avoid", "really", "dont", "don't", "don’t", "correction",
    "spend", "spending", "tops", "coloured", "colour", "color", "shade", "wala",
    "ghar", "parso", "abhi", "roka", "onam", "pongal", "navratri", "convocation",
    "farewell", "reunion", "picnic", "gym", "everyday", "regular", "casual-wear",
    "pakka", "ekdam", "bilkul", "zaroor", "humesha", "turant", "snug", "sturdy",
    "chic", "swanky", "rugged", "fab", "lit", "dope", "asli", "boss-lady",
    "bhabhi", "chacha", "mausi", "behen", "bhanja",
}

PROTECTED_WORDS = {
    "short", "shorts", "read", "back", "long", "light", "dark", "good",
    "nice", "best", "fine", "soft", "warm", "cool", "wear", "worn",
    "gift", "work", "wide", "tight", "loose", "plain", "print",
}

CURRENCY_WORDS = {"rs", "rs.", "inr", "rupee", "rupees", "rupaye", "rupiyaa", "rupeez", "rps", "bucks", "₹"}
_CTRL_ZW_RE = re.compile(r"[\x00-\x1f\x7f\u200b-\u200f\ufeff]+")
_TRIPLE_CHAR_RE = re.compile(r"([a-z])\1{2,}")


def _collapse_repeats(s):
    return _TRIPLE_CHAR_RE.sub(r"\1\1", s)


def _clean_token(tok):
    s = _CTRL_ZW_RE.sub("", str(tok)).strip()
    s = s.strip("()[]{}.,?!:;\"“”")
    s = re.sub(r"['’]s$", "", s, flags=re.IGNORECASE)
    s = s.strip("()[]{}.,?!:;\"“”")
    return s


def _osa_distance(a, b, max_dist=2):
    la, lb = len(a), len(b)
    if abs(la - lb) > max_dist:
        return max_dist + 1
    if a == b:
        return 0
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            cost = 0 if ai == bj else 1
            d = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and ai == b[j - 2] and a[i - 2] == bj:
                d = min(d, dp[i - 2][j - 2] + 1)
            dp[i][j] = d
    return dp[la][lb]


def parse_number_phrase(tokens):
    if not tokens:
        return None
    cleaned = []
    for tok in tokens:
        raw_t = _CTRL_ZW_RE.sub("", str(tok)).lower().strip().strip("()[]{}.,?!:;\"“”")
        if not raw_t:
            continue
        if raw_t in ("nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity"):
            return None
        if raw_t.startswith("-") and not re.fullmatch(r"/-\s*", raw_t):
            return None
        if "-" in raw_t and not raw_t.endswith("/-"):
            return None
        if re.fullmatch(r"[+-]?\d+(?:\.\d+)?e[+-]?\d+", raw_t):
            return None
        t = re.sub(r"(?:\s*/-|\s*(?:rs\.?|inr|rupees?|rupaye|rupiyaa|rupeez|rps|bucks|₹))+$", "", raw_t).strip()
        t = _collapse_repeats(t)
        if not t or t in CURRENCY_WORDS:
            continue
        cleaned.append(t)
    if not cleaned:
        return None
    text = re.sub(r"\s*/-\s*$", "", " ".join(cleaned)).strip()
    m = re.fullmatch(r"(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d+)?)\s*(k)?", text)
    if m:
        num_str = m.group(1).replace(",", "")
        if len(num_str.split(".", 1)[0]) > 9 or len(num_str) > 12:
            return None
        val = float(num_str)
        if m.group(2) == "k":
            val *= 1000
        if not math.isfinite(val) or val < 0 or val > 1e9:
            return None
        return int(round(val))

    ws = [
        _collapse_repeats(w)
        for w in re.findall(r"[a-z0-9.]+", text)
        if w not in ("rs", "rupees", "rupee", "rupaye", "rupiyaa", "rupeez", "rps", "bucks", "inr", "and")
    ]
    if not ws:
        return None

    hundred_words = ("hundred", "hunred", "hundret", "hndred", "sau")
    thousand_words = ("thousand", "thousnad", "thouusand", "hazaar", "hazar", "hjar", "hajaar", "grand")
    multipliers = hundred_words + thousand_words

    if len(ws) >= 3 and "half" in ws:
        idx = ws.index("half")
        if idx >= 1 and idx + 1 < len(ws) and ws[idx + 1] in thousand_words + ("k",):
            base_w = ws[idx - 2] if (idx >= 2 and ws[idx - 1] == "a") else ws[idx - 1]
            if base_w in SMALL_NUMS:
                return int(round((SMALL_NUMS[base_w] + 0.5) * 1000))
            if re.fullmatch(r"\d{1,6}", base_w):
                return int(round((int(base_w) + 0.5) * 1000))

    if ws[0] == "dedh" and len(ws) == 2:
        mult = 1000 if ws[1] in thousand_words + ("k",) else (100 if ws[1] in hundred_words else 0)
        if mult:
            return int(round(1.5 * mult))
    if ws[0] in ("dhai", "adhaai") and len(ws) == 2:
        mult = 1000 if ws[1] in thousand_words + ("k",) else (100 if ws[1] in hundred_words else 0)
        if mult:
            return int(round(2.5 * mult))
    if ws[0] in ("saadhe", "sadhe", "sade", "sava", "sawa", "paune") and len(ws) == 3:
        base = SMALL_NUMS.get(ws[1])
        mult = 1000 if ws[2] in thousand_words + ("k",) else (100 if ws[2] in hundred_words else 0)
        if base is not None and mult:
            delta = 0.5 if ws[0] in ("saadhe", "sadhe", "sade") else (0.25 if ws[0] in ("sava", "sawa") else -0.25)
            return int(round((base + delta) * mult))

    digit_mults = multipliers + ("k",)
    total, current, matched = 0, 0, False
    for idx_w, w in enumerate(ws):
        if w in SMALL_NUMS:
            current += SMALL_NUMS[w]
            matched = True
        elif re.fullmatch(r"\d{1,6}(?:\.\d+)?", w) and current == 0 and (
            (idx_w + 1 < len(ws) and ws[idx_w + 1] in digit_mults) or total > 0
        ):
            val_w = float(w)
            if not math.isfinite(val_w):
                return None
            current += val_w
            matched = True
        elif w in ("a", "an") and idx_w + 1 < len(ws) and ws[idx_w + 1] in multipliers:
            current += 1
            matched = True
        elif w in hundred_words:
            current = (current or 1) * 100
            matched = True
        elif w in thousand_words:
            total += (current or 1) * 1000
            current = 0
            matched = True
        elif w == "k":
            if not matched or current <= 0:
                return None
            total += current * 1000
            current = 0
        else:
            return None
    return int(round(total + current)) if matched else None


class SystemRCardinalityEstimator:
    """PostgreSQL / System-R marginal selectivity estimator (zero product_id storage)."""

    def __init__(self, catalogue):
        self.cat_n = Counter()
        self.cat_vals = defaultdict(lambda: defaultdict(set))
        self.cat_prices = defaultdict(list)
        for p in catalogue:
            c = p["category"]
            self.cat_n[c] += 1
            for f in ("brand", "colour", "size"):
                if p[f]:
                    self.cat_vals[c][f].add(p[f].lower())
            self.cat_prices[c].append(p["price"])
        for c in self.cat_prices:
            self.cat_prices[c].sort()
        self.categories = sorted(self.cat_n.keys())

    def estimate(self, filters):
        if not filters:
            return float(sum(self.cat_n.values()))
        target_cats = [filters["category"]] if "category" in filters else self.categories
        total = 0.0
        for c in target_cats:
            if c not in self.cat_n:
                continue
            compatible = True
            sel = 1.0
            for f in ("brand", "colour", "size"):
                if f in filters:
                    v = str(filters[f]).lower()
                    vals = self.cat_vals[c][f]
                    if not vals or v not in vals:
                        compatible = False
                        break
                    sel *= 1.0 / len(vals)
            if not compatible:
                continue
            if "max_price" in filters:
                prices = self.cat_prices[c]
                cnt_le = sum(1 for pr in prices if pr <= filters["max_price"])
                if cnt_le == 0:
                    continue
                sel *= cnt_le / len(prices)
            total += self.cat_n[c] * sel
        return total


class Agent:
    """Incremental anticipatory commerce agent with System-R cardinality & EV-derived regime gating."""

    REGIME_BETA_PRIORS = {
        "mid_repair_or_incomplete": (1.0, 19.0),  # 0.050: locked while unresolved repair cue awaits overwrite
        "repair_or_incomplete": (2.0, 18.0),      # ~0.100: hold during repair / incomplete phrases
        "accumulating": (1.0, 24.0),              # ~0.040: prior base (blended with SysR density)
        "slots_ready_ambiguous": (11.0, 9.0),     # ~0.550: ready slots but N_hat still > cutoff
        "cooldown_arming": (17.0, 3.0),           # ~0.850: conservative shrinkage below 0.92 EV gate
        "survival_verified": (19.0, 1.0),         # ~0.950: passed 1-word clean survival clock
        "post_correction_resolved": (24.0, 1.0),  # ~0.960: resolved cleanly after self-repair
        "discourse_closure_ready": (99.0, 1.0),   # ~0.990: explicit utterance closure with ready slots
    }

    def __init__(self, tools, max_wasted_searches=None, n_hat_thresh=1.6, wait_clean_words=1, strict_finish=False):
        self.tools = tools
        if max_wasted_searches is None:
            env_cap = os.environ.get("MAX_WASTED_SEARCHES")
            if env_cap is not None and env_cap.strip() != "":
                try:
                    max_wasted_searches = max(0, int(env_cap.strip()))
                except ValueError:
                    max_wasted_searches = None
        else:
            max_wasted_searches = max(0, int(max_wasted_searches))
        self.max_wasted_searches = max_wasted_searches
        self.n_hat_thresh = n_hat_thresh
        self.wait_clean_words = wait_clean_words
        self.p_thresh = 0.92
        self.strict_finish = strict_finish

        cat = load_catalogue()
        self.estimator = SystemRCardinalityEstimator(cat)
        self.brands = sorted({p["brand"] for p in cat if p["brand"]}, key=len, reverse=True)
        self.brand_map = {b.lower(): b for b in self.brands}
        self.brand_words = {b.lower(): b for b in self.brands if " " not in b}
        self.brand_nospace = {re.sub(r"\s+", "", bl): b_orig for bl, b_orig in self.brand_map.items()}
        self.valid_sizes = {p["size"].upper() for p in cat if p["size"]}
        self.sizeless_cats = {
            c for c in {p["category"] for p in cat}
            if all(not p["size"] for p in cat if p["category"] == c)
        }
        df = Counter()
        for p in cat:
            toks = set(re.findall(r"[a-z0-9]+", f"{p['title']} {p['description']}".lower()))
            for tok in toks:
                df[tok] += 1
        n_docs = len(cat)
        self.idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
        self._fuzzy_cache = {}
        self.start("default")

    def start(self, request_id):
        self.words = []
        self.searches_used = 0
        self.last_searched_filters = None
        self.last_search_call = None
        self.last_hits = []
        self.singleton_cache = {}
        self.search_cache = {}
        self.complete_searches = []
        self._finish_cache = None
        self.committed_id = None
        self.committed_rec = None
        self.committed_filters = None
        self.correction_seen_at = None
        self.corr_unresolved = False
        self.corr_cue_count = 0
        self.last_filter_change_at = 0
        self.prev_filters = {}
        self.last_signals = {}
        self.ready_at = None
        self.ready_end_punct = False
        self.clean_words_since = 0
        self.probed_filter_keys = set()

    def _is_negated_at(self, text, start_idx):
        prefix = text[max(0, start_idx - 26):start_idx].strip()
        cues = (
            r"not(?:\s+(?:really|a|an|the|in|by|from))?",
            r"without",
            r"avoid",
            r"except",
            r"forget",
            r"scratch",
            r"instead\s+of",
            r"other\s+than",
            r"apart\s+from",
            r"don['’]?t\s+want(?:\s+(?:a|an|the|any))?",
            r"do\s+not\s+want(?:\s+(?:a|an|the|any))?",
        )
        return bool(re.search(rf"(?:^|\s)(?:{'|'.join(cues)})$", prefix))

    def _is_negated_tok(self, idx, ltoks):
        if idx > 0 and ltoks[idx - 1] in ("not", "without", "avoid", "except", "forget", "scratch"):
            return True
        if idx > 1 and (ltoks[idx - 2], ltoks[idx - 1]) in {
            ("instead", "of"), ("other", "than"), ("apart", "from"),
            ("not", "really"), ("not", "a"), ("not", "an"), ("not", "the"),
            ("not", "in"), ("not", "by"), ("not", "from"),
            ("don't", "want"), ("don’t", "want"), ("dont", "want"),
        }:
            return True
        if idx > 2 and (ltoks[idx - 3], ltoks[idx - 2], ltoks[idx - 1]) in {
            ("do", "not", "want"),
            ("don't", "want", "any"), ("don’t", "want", "any"), ("dont", "want", "any"),
            ("don't", "want", "a"), ("don’t", "want", "a"), ("dont", "want", "a"),
            ("don't", "want", "an"), ("don’t", "want", "an"), ("dont", "want", "an"),
            ("don't", "want", "the"), ("don’t", "want", "the"), ("dont", "want", "the"),
        }:
            return True
        if idx > 3 and (ltoks[idx - 4], ltoks[idx - 3], ltoks[idx - 2]) == ("do", "not", "want") and ltoks[idx - 1] in ("any", "a", "an", "the"):
            return True
        return False

    def _fuzzy_lookup(self, word, vocab_dict):
        if (
            not word
            or len(word) < 5
            or len(word) > 32
            or not word.isascii()
            or not word.isalpha()
            or word in STOPWORDS
            or word in SMALL_NUMS
            or word in REPAIR_WORDS
            or word in PROTECTED_WORDS
        ):
            return None
        w_norm = _collapse_repeats(word)
        cache_key = (id(vocab_dict), w_norm)
        if cache_key in self._fuzzy_cache:
            return self._fuzzy_cache[cache_key]
        lw = len(w_norm)
        max_d = 1 if lw <= 6 else 2
        best_rank = None
        best_key = None
        for cand in vocab_dict:
            if not cand.replace(" ", "").isascii():
                continue
            if lw <= 6 and cand[0] != w_norm[0]:
                continue
            if abs(len(cand) - lw) > max_d:
                continue
            d = _osa_distance(w_norm, cand, max_d)
            if d <= max_d:
                key_rank = (d, 0 if cand[0] == w_norm[0] else 1, abs(len(cand) - lw), cand)
                if best_rank is None or key_rank < best_rank:
                    best_rank = key_rank
                    best_key = cand
        res = vocab_dict[best_key] if best_key is not None else None
        if len(self._fuzzy_cache) > 8192:
            self._fuzzy_cache.clear()
        self._fuzzy_cache[cache_key] = res
        return res

    @staticmethod
    def _is_unsupported_size(cand, valid_sizes):
        if not cand:
            return False
        if re.fullmatch(r"\d{1,2}\.\d", cand):
            return True
        if re.fullmatch(r"(?:[3-9]x[sl]|xxxs|xxxl|xxs)", cand):
            return True
        if cand.isdigit() and len(cand) <= 3 and int(cand) < 100 and cand not in valid_sizes:
            return True
        return False

    def _extract_state(self, words):
        clean_words = []
        for w in words:
            cw = _CTRL_ZW_RE.sub("", str(w))
            if cw.strip():
                clean_words.append(cw)
        raw_text = " ".join(clean_words)
        lower = re.sub(r"['’]s\b", "", raw_text.lower())
        clean_text = re.sub(r"[()\[\]{}.,?!;:\"“”]+", " ", lower)
        clean_text = re.sub(r"\s+", " ", clean_text).strip()
        clean_text_collapsed = _collapse_repeats(clean_text)
        filters = {}

        # 1. BRAND
        brand_hits = []
        for bl, b_orig in self.brand_map.items():
            for m in re.finditer(rf"\b{re.escape(bl)}\b", clean_text_collapsed):
                if not self._is_negated_at(clean_text_collapsed, m.start()):
                    brand_hits.append((m.start(), m.end(), b_orig))
        if brand_hits:
            brand_hits.sort(key=lambda x: (x[0], x[1] - x[0]))
            filters["brand"] = brand_hits[-1][2]

        # 2. CATEGORY
        cat_hits, used_cat = [], []
        for phrase in SORTED_CATS:
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", clean_text_collapsed):
                s, e = m.start(), m.end()
                if any(not (e <= us or s >= ue) for us, ue in used_cat):
                    continue
                used_cat.append((s, e))
                if CATEGORY_SYNONYMS[phrase] == "caps" and re.search(r"\b(?:price|budget|bajat|spending|spend)$", clean_text_collapsed[:s].strip()):
                    continue
                if not self._is_negated_at(clean_text_collapsed, s):
                    cat_hits.append((s, e, CATEGORY_SYNONYMS[phrase]))
        if cat_hits:
            cat_hits.sort(key=lambda x: x[0])
            filters["category"] = cat_hits[-1][2]

        # 3. COLOUR
        col_hits, used_col = [], []
        for phrase in SORTED_COLS:
            for m in re.finditer(rf"\b{re.escape(phrase)}\b", clean_text_collapsed):
                s, e = m.start(), m.end()
                if any(not (e <= us or s >= ue) for us, ue in used_col):
                    continue
                used_col.append((s, e))
                if not self._is_negated_at(clean_text_collapsed, s):
                    col_hits.append((s, e, COLOUR_SYNONYMS[phrase]))
        if col_hits:
            col_hits.sort(key=lambda x: x[0])
            filters["colour"] = col_hits[-1][2]

        # 4. MAX_PRICE FIRST (mask price spans before size; never cross clause/sentence punctuation)
        tok_entries = []
        for w in clean_words:
            ct = _clean_token(w)
            if ct:
                has_punct = bool(re.search(r"[.,?!;:]$", w.strip()))
                tok_entries.append((ct, _collapse_repeats(ct.lower()), has_punct))
        toks = [e[0] for e in tok_entries]
        ltoks = [e[1] for e in tok_entries]
        tok_puncts = [e[2] for e in tok_entries]
        n = len(ltoks)

        price_hits = []
        price_token_indices = set()
        prefix_1 = {
            "under", "undder", "below", "beloww", "bilow", "bneath",
            "within", "witin", "withinn", "max", "maxm", "maximum", "maximun",
            "budget", "bajat", "budgget", "around", "about", "spend", "spending",
            "upto", "uptoo", "till", "tilll",
        }
        prefix_2 = {
            ("less", "than"), ("up", "to"), ("up", "too"), ("at", "most"), ("not", "above"),
            ("cheaper", "than"), ("price", "cap"), ("budget", "cap"), ("spending", "cap"),
            ("price", "limit"), ("budget", "is"), ("budget", "of"), ("bajat", "of"),
            ("not", "exceeding"), ("nothing", "over"), ("budget", "around"),
        }
        prefix_3 = {("not", "more", "than"), ("no", "more", "than"), ("budget", "is", "around")}
        prefix_4 = {("within", "a", "budget", "of")}
        repair_1 = {
            "correction", "wait", "actually", "acshually", "sorry", "sowwy",
            "oops", "whoops", "meant", "nahi", "meaning", "rehnedo", "maaf", "mtlb", "matlab",
        }
        repair_2 = {
            ("make", "it"), ("make", "that"), ("no", "wait"), ("change", "to"),
            ("my", "mistake"), ("forget", "that"), ("strike", "that"), ("rehnedo", "that"),
        }
        repair_3 = {("change", "that", "to"), ("galti", "ho", "gayi")}

        i = 0
        while i < n:
            start_num = None
            cue_start = i
            is_for_cue = False
            is_repair_cue = False
            if i + 3 < n and (ltoks[i], ltoks[i + 1], ltoks[i + 2], ltoks[i + 3]) in prefix_4:
                start_num = i + 4
            elif i + 2 < n and (ltoks[i], ltoks[i + 1], ltoks[i + 2]) in prefix_3:
                start_num = i + 3
            elif i + 1 < n and (ltoks[i], ltoks[i + 1]) in prefix_2:
                start_num = i + 2
            elif ltoks[i] in prefix_1:
                start_num = i + 1
            elif ltoks[i] == "for":
                start_num = i + 1
                is_for_cue = True
            elif i + 2 < n and (ltoks[i], ltoks[i + 1], ltoks[i + 2]) in repair_3:
                start_num = i + 3
                is_repair_cue = True
            elif i + 1 < n and (ltoks[i], ltoks[i + 1]) in repair_2:
                start_num = i + 2
                is_repair_cue = True
            elif ltoks[i] in repair_1:
                start_num = i + 1
                is_repair_cue = True

            if start_num is not None:
                j = start_num
                if j < n and ltoks[j] in ("rs", "rs.", "inr", "₹"):
                    j += 1
                best_val, best_end = None, j
                for end in range(j + 1, min(n, j + 7) + 1):
                    # Never extend a multi-word number phrase across sentence/clause punctuation
                    if end - 2 >= j and tok_puncts[end - 2]:
                        break
                    val = parse_number_phrase(ltoks[j:end])
                    if val is not None and val >= 100:
                        if is_for_cue:
                            has_cur_mark = any(
                                ("₹" in t or t.endswith("/-"))
                                for t in ltoks[start_num:end]
                            )
                            if not has_cur_mark:
                                continue
                        if is_repair_cue and not (price_hits or val >= 200):
                            continue
                        best_val, best_end = val, end
                if best_val is not None:
                    price_hits.append((best_end, best_val))
                    price_token_indices.update(range(cue_start, best_end))
                    i = best_end
                    continue
            suf_1 = ltoks[i] in ("tak", "tk", "max", "maximum", "maximun", "maxm", "budget", "bajat", "tops", "limit")
            suf_2 = i + 1 < n and (ltoks[i], ltoks[i + 1]) in {
                ("se", "kam"), ("se", "neeche"), ("ke", "andar"), ("ke", "neeche"),
                ("or", "less"), ("or", "below"),
            }
            if suf_1 or suf_2:
                suf_len = 1 if suf_1 else 2
                for start in range(max(0, i - 6), i):
                    if any(tok_puncts[k] for k in range(start, i - 1)):
                        continue
                    val = parse_number_phrase(ltoks[start:i])
                    if val is not None and val >= 100:
                        price_hits.append((i, val))
                        price_token_indices.update(range(start, i + suf_len))
                        break
            i += 1

        if price_hits:
            price_hits.sort(key=lambda x: x[0])
            filters["max_price"] = price_hits[-1][1]

        # 5. SIZE
        masked_raw = " ".join("_" if idx in price_token_indices else tok for idx, tok in enumerate(toks))
        masked_low = _collapse_repeats(masked_raw.lower())

        size_hits, used_sz = [], []
        size_patterns = [
            (r"\b(?:extra[\s-]+extra[\s-]+large|double[\s-]+extra[\s-]+large|double[\s-]+xl|duble[\s-]+xl|dobule[\s-]+xl|2[\s-]*xl|xxl|xx[\s-]+large|sabse[\s-]+bada)\b", "XXL", masked_low),
            (r"\b(?:extra[\s-]+large|xtraa?[\s-]+large|exta[\s-]+large|x[\s-]+large|x[\s-]+lrg|xtralarge|xl)\b", "XL", masked_low),
            (r"\b(?:extra[\s-]+small|xtraa?[\s-]+small|exta[\s-]+small|x[\s-]+small|x[\s-]+sml|xtrasmall|xs|sabse[\s-]+chhota|sabse[\s-]+chota)\b", "XS", masked_low),
            (r"\b(?:medium|medim|mediam|med|mid[\s-]+size)\b", "M", masked_low),
            (r"\b(?:small|sml|chhota|chota)\b", "S", masked_low),
            (r"\b(?:large|lage|lareg|bada)\b", "L", masked_low),
            (r"\bsize\s+sm\b|\bsm\s+size\b|\b(?:make\s+that|make\s+it|change\s+(?:that\s+)?to)\s+sm\b", "S", masked_low),
            (r"\bsize\s+md\b|\bmd\s+size\b|\b(?:make\s+that|make\s+it|change\s+(?:that\s+)?to)\s+md\b", "M", masked_low),
            (r"\bsize\s+lg\b|\blg\s+size\b|\b(?:make\s+that|make\s+it|change\s+(?:that\s+)?to)\s+lg\b", "L", masked_low),
            (r"\bsize\s+(s|m|l)\b", None, masked_low),
            (r"(?<!['’])\b(s|m|l)\s+size\b", None, masked_low),
            (r"(?<!['’])\b(S|M|L)\b", None, masked_raw),
        ]
        for pat, fixed_val, src in size_patterns:
            for m in re.finditer(pat, src):
                s, e = m.start(), m.end()
                if any(not (e <= us or s >= ue) for us, ue in used_sz):
                    continue
                used_sz.append((s, e))
                if not self._is_negated_at(masked_low, s):
                    size_hits.append((s, e, fixed_val or m.group(1).upper()))

        num_word = r"(?:six|seven|sevven|eight|eihgt|nine|ninee|ten|eleven|chhe|che|saat|sat|aath|ath|nau|das|gyarah|0*6|0*7|0*8|0*9|0*10|0*11|0*28|0*30|0*32|0*34|0*36)"
        num_patterns = [
            rf"\b(?:size|uk|waist|kamar|sz)\s+({num_word})(?!\.\d)\b",
            rf"\b({num_word})(?!\.\d)\s+(?:uk|(?:(?:inch|inches)\s+)?(?:waist|kamar)|size|sz|number)\b",
            r"\b(?:size|uk|sz)([6-9]|10|11|28|30|32|34|36)(?!\.\d)\b",
            r"\bw(28|30|32|34|36)(?!\.\d)\b",
            r"\b(6|7|8|9|10|11)(?!\.\d)uk\b",
        ]
        repair_num_pat = rf"\b(?:actually(?:\s+make\s+that)?|acshually|meant|mean|sorry|sowwy|oops|whoops|nahi|meaning|maaf|mtlb|matlab|correction|wait|no\s+wait|make\s+that|change\s+(?:that\s+)?to|make\s+it|my\s+mistake|galti\s+ho\s+gayi)\s+({num_word})(?!\.\d)\b"
        for pat in num_patterns + [repair_num_pat]:
            is_bare_repair = (pat == repair_num_pat)
            for m in re.finditer(pat, masked_low):
                tok = m.group(1)
                tok_norm = tok.lstrip("0") or "0" if tok.isdigit() else tok
                val = str(SMALL_NUMS[tok_norm]) if tok_norm in SMALL_NUMS else tok_norm
                if val in self.valid_sizes:
                    s, e = m.start(), m.end()
                    if any(not (e <= us or s >= ue) for us, ue in used_sz):
                        continue
                    if is_bare_repair and not any(prev_e <= s for _, prev_e, _ in size_hits):
                        continue
                    used_sz.append((s, e))
                    if not self._is_negated_at(masked_low, s):
                        size_hits.append((s, e, val))

        if size_hits:
            size_hits.sort(key=lambda x: x[1])
            filters["size"] = size_hits[-1][2]

        # Out-of-catalogue / half-size / extra-size guard
        size_cues = {"size", "uk", "waist", "kamar", "sz", "number"}
        bad_size_tok_idx = -1
        for idx_t, tok in enumerate(ltoks):
            if idx_t in price_token_indices:
                continue
            cand = None
            if tok in size_cues:
                if idx_t + 1 < n and (idx_t + 1) not in price_token_indices and self._is_unsupported_size(ltoks[idx_t + 1], self.valid_sizes):
                    cand = ltoks[idx_t + 1]
                elif idx_t > 0 and (idx_t - 1) not in price_token_indices and self._is_unsupported_size(ltoks[idx_t - 1], self.valid_sizes):
                    cand = ltoks[idx_t - 1]
            else:
                mg = re.fullmatch(r"(?:size|uk|waist|kamar|sz|w)([0-9]+(?:\.\d+)?|(?:[3-9]x[sl]|xxxs|xxxl|xxs))", tok)
                if mg and self._is_unsupported_size(mg.group(1), self.valid_sizes):
                    cand = mg.group(1)
            if cand is not None and not self._is_negated_tok(idx_t, ltoks):
                bad_size_tok_idx = idx_t
        unresolved_constraint = False
        if bad_size_tok_idx >= 0 and "size" in filters and size_hits:
            pos_cursor = 0
            bad_char_pos = -1
            for k_idx, tk in enumerate(toks):
                found_at = masked_low.find("_" if k_idx in price_token_indices else _collapse_repeats(tk.lower()), pos_cursor)
                if found_at >= 0:
                    if k_idx == bad_size_tok_idx:
                        bad_char_pos = found_at
                    pos_cursor = found_at + len(tk)
            unresolved_constraint = bad_char_pos >= size_hits[-1][1]
        elif bad_size_tok_idx >= 0:
            unresolved_constraint = True

        # 5b. SAFE FUZZY TYPO RECOVERY with strict negation guarding
        if "brand" not in filters:
            for idx_t in range(n - 1, -1, -1):
                if idx_t in price_token_indices or self._is_negated_tok(idx_t, ltoks):
                    continue
                fz = self._fuzzy_lookup(ltoks[idx_t], self.brand_words)
                if fz:
                    filters["brand"] = fz
                    break
        if "brand" not in filters and n >= 2:
            for idx_t in range(n - 2, -1, -1):
                if idx_t in price_token_indices or (idx_t + 1) in price_token_indices:
                    continue
                if self._is_negated_tok(idx_t, ltoks) or self._is_negated_tok(idx_t + 1, ltoks):
                    continue
                w1, w2 = ltoks[idx_t], ltoks[idx_t + 1]
                if (w1 in STOPWORDS or w2 in STOPWORDS or w1 in SMALL_NUMS or w2 in SMALL_NUMS
                        or w1 in REPAIR_WORDS or w2 in REPAIR_WORDS):
                    continue
                concat = w1 + w2
                fz = self._fuzzy_lookup(concat, self.brand_nospace)
                if fz is None and concat.endswith(("ee", "ie")):
                    fz = self._fuzzy_lookup(concat[:-2] + "y", self.brand_nospace)
                if fz:
                    filters["brand"] = fz
                    break
        if "category" not in filters:
            m_shoes = list(re.finditer(r"\b(?:run+ing|jog+ing)\s+shoe", clean_text_collapsed))
            valid_shoes = [m_s for m_s in m_shoes if not self._is_negated_at(clean_text_collapsed, m_s.start())]
            if valid_shoes:
                filters["category"] = "running shoes"
            elif not m_shoes:
                for idx_t in range(n - 1, -1, -1):
                    if idx_t in price_token_indices or self._is_negated_tok(idx_t, ltoks):
                        continue
                    fz = self._fuzzy_lookup(ltoks[idx_t], SINGLE_WORD_CATS)
                    if fz:
                        filters["category"] = fz
                        break
        fuzzy_col_hits = []
        for idx_t, tok in enumerate(ltoks):
            if idx_t in price_token_indices or tok in COLOUR_SYNONYMS or tok in self.brand_words or tok in CATEGORY_SYNONYMS:
                continue
            if self._is_negated_tok(idx_t, ltoks):
                continue
            fz = self._fuzzy_lookup(tok, SINGLE_WORD_COLS)
            if fz:
                fuzzy_col_hits.append((idx_t, fz))
        if fuzzy_col_hits and ("colour" not in filters or fuzzy_col_hits[-1][0] == n - 1):
            if "colour" not in filters:
                filters["colour"] = fuzzy_col_hits[-1][1]
            else:
                last_exact_pos = max(
                    (idx_t for idx_t, tok in enumerate(ltoks) if tok in COLOUR_SYNONYMS and not self._is_negated_tok(idx_t, ltoks)),
                    default=-1,
                )
                if fuzzy_col_hits[-1][0] > last_exact_pos:
                    filters["colour"] = fuzzy_col_hits[-1][1]

        if filters.get("category") in self.sizeless_cats:
            filters.pop("size", None)

        # 6. DISCOURSE SIGNALS
        corr_matches = list(re.finditer(
            r"\b(oops|whoops|sorry|sowwy|no,\s*change|no\s+no|wait,\s*i\s+meant|actually|acshually|i\s+mean|make\s+that|make\s+it|or\s+rather|nahi|matlab|mtlb|ruko|rehnedo|maaf|meaning|never\s+mind|scratch\s+that|forget\s+that|strike\s+that|instead\s+of|balki|galat|correction|my\s+bad|my\s+mistake|galti\s+ho\s+gayi|hold\s+on|on\s+second\s+thought)\b",
            lower,
        ))
        has_corr = bool(corr_matches)
        direct_not = (len(ltoks) >= 2 and ltoks[-2] == "not" and ltoks[-1] != "more")
        in_corr = (
            direct_not
            or (len(ltoks) >= 2 and (ltoks[-2], ltoks[-1]) in {
                ("my", "bad"), ("my", "mistake"), ("galti", "ho"), ("ho", "gayi"),
                ("hold", "on"), ("on", "second"), ("forget", "that"), ("strike", "that"),
                ("rehnedo", "that"),
            })
            or (len(ltoks) >= 3 and (ltoks[-3], ltoks[-2], ltoks[-1]) in {("on", "second", "thought"), ("galti", "ho", "gayi")})
            or bool(re.search(
                r"\b(oops|whoops|sorry|sowwy|no|change|that|wait|meant|mean|actually|acshually|make|rather|nahi|matlab|mtlb|ruko|rehnedo|maaf|meaning|instead|never|scratch|forget|strike|yaar|balki|galat|mistake|correction)\b",
                " ".join(ltoks[-2:]),
            ))
        )
        price_num_leaders = {
            "under", "undder", "below", "beloww", "bilow", "bneath",
            "within", "witin", "withinn", "max", "maxm", "maximum", "maximun",
            "budget", "bajat", "budgget", "around", "about",
            "spend", "spending", "than", "to", "upto", "uptoo", "till", "tilll",
            "at", "most", "above", "over", "exceeding", "of",
            "rs", "rs.", "inr", "₹", "cap", "limit",
        }
        tok_sub100 = bool(ltoks) and (
            ltoks[-1] in SMALL_NUMS or (ltoks[-1].isdigit() and len(ltoks[-1]) <= 2)
        )
        trailing_price_num = tok_sub100 and (
            (len(ltoks) >= 2 and ltoks[-2] in price_num_leaders)
            or (len(ltoks) >= 3 and ltoks[-3] in price_num_leaders and ltoks[-2] in SMALL_NUMS)
        )
        in_incomplete = (
            bool(ltoks) and (
                ltoks[-1] in INCOMPLETE_LEADERS
                or (len(ltoks) >= 2 and (ltoks[-2], ltoks[-1]) in {
                    ("less", "than"), ("up", "to"), ("up", "too"), ("not", "more"), ("one", "more"),
                    ("at", "most"), ("not", "above"), ("no", "more"), ("within", "a"),
                    ("price", "limit"), ("budget", "is"), ("budget", "of"), ("bajat", "of"),
                    ("not", "exceeding"), ("price", "cap"), ("budget", "cap"), ("spending", "cap"),
                    ("nothing", "over"), ("budget", "around"), ("is", "around"),
                })
            )
        )

        closure = False
        if n >= 4:
            w = ltoks[-1]
            prev = ltoks[-2]
            prev2 = ltoks[-3]
            if w in ("please", "thanks", "thank", "shukriya", "dhanyavaad",
                     "chahiye", "chaiye", "milega", "milegi", "urgently",
                     "asap", "if", "as", "nothing", "dikhao", "dikhana",
                     "hai", "batao", "bhejo", "available"):
                closure = True
            elif w == "need" and prev != "i":
                closure = True
            elif w == "for" and prev != "looking" and "max_price" in filters:
                closure = True
            elif prev == "for" and prev2 != "looking" and w not in ("under", "below", "less", "max", "around", "about", "rs", "₹"):
                closure = True

        return filters, {
            "has_corr": has_corr,
            "corr_count": len(corr_matches),
            "in_corr": in_corr,
            "in_incomplete": in_incomplete,
            "trailing_price_num": trailing_price_num,
            "closure": closure,
            "unresolved_constraint": unresolved_constraint,
        }

    def _slots_ready(self, filters):
        cat = filters.get("category")
        if not cat:
            return len(filters) >= 3
        if cat in self.sizeless_cats:
            return len(filters) >= 2
        return "size" in filters and len(filters) >= 3

    def _idf_query(self, words):
        toks = re.findall(r"[a-z0-9]+", " ".join(words).lower())
        scored = sorted({t for t in toks if t in self.idf}, key=lambda t: -self.idf[t])
        return " ".join(scored[:8]) if scored else " ".join(words)

    @staticmethod
    def _filters_cover(old_f, new_f):
        for k, v in old_f.items():
            if k == "max_price":
                if new_f.get("max_price") is None or new_f["max_price"] > v:
                    return False
            elif k == "min_price":
                if new_f.get("min_price") is None or new_f["min_price"] < v:
                    return False
            elif k == "size":
                if new_f.get("size") is None or str(new_f["size"]).lower() != str(v).lower():
                    return False
            elif new_f.get(k) != v:
                return False
        return True

    @property
    def committed_pid(self):
        return self.committed_id

    def _search_budget_exhausted(self):
        return (
            self.max_wasted_searches is not None
            and self.searches_used >= 1 + self.max_wasted_searches
        )

    def _run_search(self, query, filters, k=5):
        f_key = tuple(sorted(filters.items()))
        if f_key in self.singleton_cache:
            return self.singleton_cache[f_key]
        for old_f, old_hits in self.complete_searches:
            if self._filters_cover(old_f, filters):
                kept = [h for h in old_hits if self._matches(h, filters)]
                if len(kept) <= 1:
                    if len(kept) == 1:
                        self.singleton_cache[f_key] = kept
                    return kept
        call_key = (f_key, query, k)
        if self.last_search_call == call_key:
            return self.last_hits
        if self._search_budget_exhausted():
            if f_key in self.search_cache:
                return self.search_cache[f_key][:k]
            return []
        hits = self.tools.search(query, filters, k=k)
        self.searches_used += 1
        self.last_searched_filters = f_key
        self.last_search_call = call_key
        self.last_hits = hits
        if f_key not in self.search_cache or len(hits) >= len(self.search_cache[f_key]):
            self.search_cache[f_key] = list(hits)
        if k >= 25 and len(hits) < k:
            self.complete_searches.append((dict(filters), list(hits)))
        if len(hits) == 1:
            self.singleton_cache[f_key] = hits
        return hits

    def _best_cached_hit(self, query, filters):
        f_key = tuple(sorted(filters.items()))
        if f_key in self.singleton_cache and self.singleton_cache[f_key]:
            return self.singleton_cache[f_key][0]["product_id"]
        if f_key in self.search_cache and self.search_cache[f_key]:
            return self.search_cache[f_key][0]["product_id"]
        q_toks = set(re.findall(r"[a-z0-9]+", query.lower()))

        def rank_candidates(cands):
            def key_fn(idx_p):
                idx_p_i, p = idx_p
                text_toks = set(re.findall(r"[a-z0-9]+", f"{p['title']} {p['description']} {p['brand']} {p['colour']} {p['category']}".lower()))
                return (len(q_toks & text_toks), -idx_p_i)
            return max(enumerate(cands), key=key_fn)[1]["product_id"]

        for old_f, old_hits in reversed(self.complete_searches):
            if self._filters_cover(old_f, filters):
                kept = [h for h in old_hits if self._matches(h, filters)]
                if kept:
                    return rank_candidates(kept)
        cached_pools = [list(self.last_hits)] + list(self.search_cache.values()) + [h for _, h in self.complete_searches]
        seen = []
        seen_ids = set()
        for pool in cached_pools:
            for p in pool:
                pid = p["product_id"]
                if pid not in seen_ids and self._matches(p, filters):
                    seen_ids.add(pid)
                    seen.append(p)
        if seen:
            return rank_candidates(seen)
        if not self.strict_finish:
            for drop in ("max_price", "brand", "colour", "size"):
                if drop in filters:
                    relaxed = dict(filters)
                    relaxed.pop(drop, None)
                    rel_seen = []
                    rel_ids = set()
                    for pool in cached_pools:
                        for p in pool:
                            pid = p["product_id"]
                            if pid not in rel_ids and self._matches(p, relaxed):
                                rel_ids.add(pid)
                                rel_seen.append(p)
                    if rel_seen:
                        return rank_candidates(rel_seen)
        return self.committed_pid

    def observe(self, word):
        self.words.append(word)
        t = len(self.words)
        if t > 200:
            return {"filters": dict(self.prev_filters), "confidence": 0.5}
        filters, sig = self._extract_state(self.words)
        self.last_signals = sig
        n_hat = self.estimator.estimate(filters)
        w_clean = _collapse_repeats(word.strip(".,?!;:").lower())

        old_filters = self.prev_filters
        true_overwrite = any(
            old_filters.get(k) is not None and filters.get(k) != old_filters[k]
            for k in old_filters
        )
        new_corr_cue = sig["corr_count"] > self.corr_cue_count
        self.corr_cue_count = sig["corr_count"]

        filter_changed = (filters != old_filters)
        if filter_changed:
            self.last_filter_change_at = t
            self.prev_filters = dict(filters)
        if true_overwrite:
            self.corr_unresolved = False
        if new_corr_cue and not true_overwrite:
            self.corr_unresolved = True
        if sig["has_corr"] and self.correction_seen_at is None:
            self.correction_seen_at = t

        eff_incomplete = sig["in_incomplete"] or (
            self.max_wasted_searches == 0 and bool(sig.get("trailing_price_num"))
        )
        if self.corr_unresolved or sig.get("unresolved_constraint") or sig["in_corr"] or w_clean in REPAIR_WORDS:
            self.ready_at = None
            self.clean_words_since = 0

        if self.ready_at is not None and not filter_changed:
            if w_clean not in UNIT_SUFFIXES and w_clean not in INCOMPLETE_LEADERS and not eff_incomplete:
                self.clean_words_since += 1
        elif filter_changed:
            self.ready_at = None
            self.clean_words_since = 0

        post_corr_resolved = (
            self.correction_seen_at is not None
            and not self.corr_unresolved
            and not sig.get("unresolved_constraint")
            and not sig["in_corr"]
            and not eff_incomplete
            and self.last_filter_change_at >= self.correction_seen_at
            and t >= self.last_filter_change_at
        )

        cat = filters.get("category")
        eff_thresh = 2.5 if (cat in self.sizeless_cats) else self.n_hat_thresh
        needed = self.wait_clean_words + (1 if self.ready_end_punct else 0)

        if self.corr_unresolved or sig.get("unresolved_constraint"):
            regime = "mid_repair_or_incomplete"
        elif sig["in_corr"] or eff_incomplete:
            regime = "repair_or_incomplete"
        elif sig["closure"] and self._slots_ready(filters):
            regime = "discourse_closure_ready"
        elif post_corr_resolved and n_hat <= eff_thresh * 1.5 and self._slots_ready(filters):
            regime = "post_correction_resolved"
        elif self.ready_at is not None:
            regime = "survival_verified" if self.clean_words_since >= needed else "cooldown_arming"
        elif self._slots_ready(filters):
            regime = "slots_ready_ambiguous"
        else:
            regime = "accumulating"

        alpha, beta = self.REGIME_BETA_PRIORS[regime]
        p_regime = alpha / (alpha + beta)
        if regime == "accumulating":
            sysr_p = min(0.85, 1.0 / math.sqrt(max(0.25, n_hat))) if filters else 0.0
            p_safe = 0.70 * p_regime + 0.30 * sysr_p
        else:
            p_safe = p_regime

        commit_pid = None
        f_key = tuple(sorted(filters.items()))
        can_speculate = (
            self.max_wasted_searches is None
            or (
                self.searches_used < 1 + self.max_wasted_searches
                and (self.max_wasted_searches > 0 or p_safe >= self.p_thresh)
            )
        )
        if (
            self.committed_id is None
            and not self.corr_unresolved
            and not sig.get("unresolved_constraint")
            and p_safe >= self.p_thresh
            and self._slots_ready(filters)
            and f_key not in self.probed_filter_keys
            and can_speculate
            and (sig["closure"] or n_hat <= eff_thresh * 1.5)
        ):
            self.probed_filter_keys.add(f_key)
            hits = self._run_search(self._idf_query(self.words), filters, k=25)
            if len(hits) == 1:
                self.committed_id = hits[0]["product_id"]
                self.committed_rec = hits[0]
                self.committed_filters = dict(filters)
                commit_pid = self.committed_id

        min_sl = 2 if (cat in self.sizeless_cats) else 3
        if (
            self.committed_id is None
            and not self.corr_unresolved
            and not sig.get("unresolved_constraint")
            and self.ready_at is None
            and not sig["in_corr"]
            and not eff_incomplete
            and len(filters) >= min_sl
            and self._slots_ready(filters)
            and n_hat <= eff_thresh
        ):
            self.ready_at = t
            self.ready_end_punct = word.endswith(".")
            self.clean_words_since = 0

        out = {"filters": filters, "confidence": round(p_safe, 3)}
        if commit_pid:
            out["commit"] = commit_pid
        return out

    @staticmethod
    def _matches(p, f):
        return (
            f.get("category") in (None, p["category"])
            and f.get("colour") in (None, p["colour"])
            and f.get("brand") in (None, p["brand"])
            and (f.get("size") is None or str(f["size"]).lower() == str(p["size"]).lower())
            and (f.get("max_price") is None or p["price"] <= f["max_price"])
        )

    @staticmethod
    def _is_monotonic_extension(f_commit, f_final):
        if not f_commit:
            return False
        for k, v in f_commit.items():
            if k == "max_price":
                if f_final.get("max_price") is None or f_final["max_price"] > v:
                    return False
            elif f_final.get(k) != v:
                return False
        return True

    def finish(self):
        if self._finish_cache is not None and self._finish_cache[0] == len(self.words):
            return self._finish_cache[1]
        filters, _ = self._extract_state(self.words)
        f_key = tuple(sorted(filters.items()))
        if f_key in self.singleton_cache:
            res = self.singleton_cache[f_key][0]["product_id"]
            self._finish_cache = (len(self.words), res)
            return res
        if (
            self.committed_rec is not None
            and self._is_monotonic_extension(self.committed_filters, filters)
            and self._matches(self.committed_rec, filters)
        ):
            self._finish_cache = (len(self.words), self.committed_id)
            return self.committed_id

        query = self._idf_query(self.words)
        if self._search_budget_exhausted():
            res = self._best_cached_hit(query, filters)
            self._finish_cache = (len(self.words), res)
            return res

        hits = self._run_search(query, filters, k=5)
        if hits:
            res = hits[0]["product_id"]
            self._finish_cache = (len(self.words), res)
            return res

        if self.strict_finish or self._search_budget_exhausted():
            res = None if self.strict_finish else self._best_cached_hit(query, filters)
            self._finish_cache = (len(self.words), res)
            return res

        for drop in ("max_price", "brand", "colour", "size"):
            if drop in filters:
                if self._search_budget_exhausted():
                    break
                relaxed = dict(filters)
                relaxed.pop(drop, None)
                hits = self._run_search(query, relaxed, k=1)
                if hits:
                    res = hits[0]["product_id"]
                    self._finish_cache = (len(self.words), res)
                    return res
        res = self._best_cached_hit(query, filters) if self._search_budget_exhausted() else None
        self._finish_cache = (len(self.words), res)
        return res
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from search import load_catalogue, search

random.seed(2026)
cat = load_catalogue()

UNSEEN_CAT = {
    "running shoes": ["trainers", "sports shoes", "running sneaker", "athletic shoes"],
    "sneakers": ["kicks", "casual shoe", "streetwear shoes"],
    "sandals": ["chappals", "flip flops", "slippers", "sliders"],
    "t-shirts": ["polo", "tees", "crewneck"],
    "shirts": ["formal shirt", "button down", "oxford shirt"],
    "jeans": ["denim", "jean", "denim pants"],
    "dresses": ["gown", "frock", "maxi"],
    "kurtas": ["kurti", "kurtis"],
    "hoodies": ["pullover", "sweatshirts"],
    "jackets": ["windbreaker", "bomber", "coat", "parka"],
    "track pants": ["lowers", "sweatpants", "track bottoms"],
    "backpacks": ["school bag", "daypack", "knapsack"],
    "caps": ["topi", "hat", "baseball cap"],
    "headphones": ["earbuds", "earphones", "headset"],
    "watches": ["ghadi", "timepiece"],
    "wallets": ["purse", "billfold", "batua"],
}

UNSEEN_COL = {
    "navy": ["dark blue", "midnight blue"],
    "olive": ["mehendi", "army green"],
    "grey": ["charcoal", "ash", "slate"],
    "gold": ["sunehra"],
    "black": ["kaali", "kala", "jet black"],
    "white": ["safed", "ivory", "off white"],
    "red": ["crimson", "lal", "scarlet"],
    "blue": ["neela", "asmani", "sky blue"],
    "green": ["hara", "emerald"],
    "yellow": ["peela", "mustard"],
    "pink": ["gulabi", "rose"],
    "brown": ["bhoora", "chocolate"],
    "maroon": ["burgundy", "wine"],
    "beige": ["cream", "khaki", "badami", "sand"],
    "silver": ["chandi"],
    "tan": ["camel"],
}

reqs, idx = [], 0
while len(reqs) < 200:
    p = cat[(idx * 7 + 3) % len(cat)]
    idx += 1
    full_f = {
        "category": p["category"],
        "colour": p["colour"],
        "size": p["size"] if p["size"] else None,
        "brand": p["brand"],
        "max_price": p["price"] + random.choice([1, 50, 100, 200]),
    }
    hits = search("", full_f, k=5)
    if len(hits) != 1 or hits[0]["product_id"] != p["product_id"]:
        continue

    cat_w = random.choice(UNSEEN_CAT[p["category"]])
    col_w = random.choice(UNSEEN_COL[p["colour"]])
    sz_w = f"size {p['size']}" if p["size"] else ""
    br_w, pr_w = p["brand"], f"under {full_f['max_price']}"
    mode = len(reqs) % 4

    if mode == 0:
        text = f"hey I need {col_w} {br_w} {cat_w} {sz_w} {pr_w} for college please"
        tags = []
    elif mode == 1:
        text = f"bhaiya ek {col_w} {cat_w} {br_w} ka {sz_w} {full_f['max_price']} tak chahiye please"
        tags = ["code_mixed"]
    elif mode == 2:
        wrong_col = random.choice([c for c in UNSEEN_COL if c != p["colour"]])
        text = f"looking for {random.choice(UNSEEN_COL[wrong_col])} {br_w} {cat_w} {sz_w} {pr_w}, sorry, make that {col_w} thanks"
        tags = ["correction"]
    else:
        text = f"show me {col_w} {cat_w} {sz_w} {pr_w}, oh and only {br_w} for travel"
        tags = ["late_constraint"]

    text = re.sub(r"\s+", " ", text).strip()
    reqs.append({
        "id": f"synth-{len(reqs)+1:04d}",
        "text": text,
        "words": text.split(" "),
        "filters": full_f,
        "target": p["product_id"],
        "tags": tags
    })

out_path = Path(__file__).resolve().parent / "synth_hidden.jsonl"
with open(out_path, "w", encoding="utf-8") as f:
    for r in reqs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Generated {len(reqs)} unseen adversarial requests in {out_path}")

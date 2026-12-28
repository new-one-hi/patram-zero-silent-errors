import json
import re
from deepdiff import DeepDiff
from json_repair import repair_json
from rapidfuzz import fuzz

INPUT_FILE = "patram_predictions_300.json"
REPORT_FILE = "audit_report.json"

def safe_parse(val):
    if isinstance(val, dict):
        return val
    if isinstance(val, str) and val.strip():
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            fixed = repair_json(val, ensure_ascii=False)
            try:
                parsed = json.loads(fixed)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
    return {}

def normalize_value(val):
    if isinstance(val, dict):
        return normalize_dict(val)
    if isinstance(val, list):
        return [normalize_value(x) for x in val]
    if val is None:
        return ""
    s = str(val).strip().lower()
    s = re.sub(r"\s+", " ", s)

    # Normalize DD/MM/YYYY or DD-MM-YYYY -> YYYY-MM-DD
    m = re.fullmatch(r"(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m:
        d, mo, y = m.groups()
        return f"{y}-{int(mo):02d}-{int(d):02d}"

    # Normalize numeric amounts
    num_candidate = re.sub(r"[₹$€,]", "", s).strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", num_candidate):
        f = float(num_candidate)
        return str(int(f)) if f.is_integer() else f"{f:.2f}"

    return s.rstrip(".,;:")

def normalize_dict(d):
    if not isinstance(d, dict):
        return {}
    return {re.sub(r"\s+", "_", str(k).strip().lower()): normalize_value(v) for k, v in d.items()}

def align_similar_keys(p1, p2, threshold=80):
    """Rename keys in p2 that clearly match an unmatched key in p1."""
    only_p1 = list(set(p1.keys()) - set(p2.keys()))
    only_p2 = list(set(p2.keys()) - set(p1.keys()))
    p2_aligned = dict(p2)
    mapped = []

    for k1 in only_p1:
        best_k2, best_score = None, 0
        for k2 in only_p2:
            score = fuzz.ratio(k1, k2)
            if score >= threshold and score > best_score:
                best_k2, best_score = k2, score
        if best_k2 is not None:
            p2_aligned[k1] = p2_aligned.pop(best_k2)
            only_p2.remove(best_k2)
            mapped.append({"pass1_key": k1, "pass2_key": best_k2, "score": round(best_score, 1)})
    return p2_aligned, mapped

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

items = data.items() if isinstance(data, dict) else enumerate(data)

report = {
    "needs_rerun": [],
    "exact_matches": [],
    "key_mismatch_only": [],
    "value_disagreements": [],
}

for item_id, entry in items:
    if not isinstance(entry, dict):
        continue

    p1 = normalize_dict(safe_parse(entry.get("pass1")))
    p2 = normalize_dict(safe_parse(entry.get("pass2")))

    if not p1 or not p2:
        report["needs_rerun"].append({
            "id": str(item_id),
            "pass1_empty": not bool(p1),
            "pass2_empty": not bool(p2),
        })
        continue

    p2_aligned, mapped_keys = align_similar_keys(p1, p2)
    diff = DeepDiff(p1, p2_aligned, ignore_order=True, ignore_string_case=True)

    if not diff:
        report["exact_matches"].append(str(item_id))
    else:
        shared_keys = set(p1.keys()) & set(p2_aligned.keys())
        val_diffs = [
            {"key": k, "pass1": p1[k], "pass2": p2_aligned[k]}
            for k in shared_keys
            if p1[k] != p2_aligned[k]
        ]
        if not val_diffs:
            # Every shared field actually AGREES; one pass just had extra/missing keys
            report["key_mismatch_only"].append({
                "id": str(item_id),
                "only_in_p1": sorted(set(p1.keys()) - shared_keys),
                "only_in_p2": sorted(set(p2_aligned.keys()) - shared_keys),
                "mapped_keys": mapped_keys,
            })
        else:
            report["value_disagreements"].append({
                "id": str(item_id),
                "value_diffs": val_diffs,
                "mapped_keys": mapped_keys,
            })

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"Exact matches (verified): {len(report['exact_matches'])}")
print(f"Key mismatch only (shared values match): {len(report['key_mismatch_only'])}")
print(f"Real value disagreements: {len(report['value_disagreements'])}")
print(f"Needs rerun (empty/broken): {len(report['needs_rerun'])}")
print(f"Full report saved to {REPORT_FILE}")
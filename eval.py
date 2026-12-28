"""Evaluation against ground truth. Reports coverage, selective risk, and routing reasons."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from src.rules import normalize_document_type, validate_invoice


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def index_records(data, key="doc_id"):
    if isinstance(data, list):
        records = data
    else:
        records = data.get("records") or data.get("results") or data.get("predictions") or []
    result = {}
    duplicates = []
    for row in records:
        raw_id = row.get(key) or row.get("id") or row.get("file", "")
        rid = Path(str(raw_id)).stem if "/" in str(raw_id) or "\\" in str(raw_id) else str(raw_id)
        if not rid:
            continue
        if rid in result:
            duplicates.append(rid)
        result[rid] = row
    return result, duplicates


def truth_fields(label):
    if not label:
        return {}
    return label.get("ground_truth") or label.get("fields") or label.get("label") or label.get("meta_gt") or {}


def prediction_fields(row):
    return row.get("selected_fields", row.get("fields", {}))


def _numeric_close(a: float, b: float, tolerance: float = 0.05) -> bool:
    return abs(a - b) <= max(tolerance, abs(b) * 0.001)


def _parse_number(val):
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        for sym in ("$", "₹", "€", "£"):
            cleaned = cleaned.replace(sym, "")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _norm_text(val) -> str:
    return re.sub(r"[,$₹€£\s]+", "", str(val).strip().lower()) if val is not None else ""


def _values_match(pred_val, truth_val, tolerance: float = 0.05) -> bool:
    if truth_val is None or truth_val == "":
        return True
    if pred_val is None or pred_val == "":
        return False

    p_num = _parse_number(pred_val)
    t_num = _parse_number(truth_val)
    if t_num is not None and p_num is not None:
        return _numeric_close(p_num, t_num, tolerance=tolerance)

    return str(pred_val).strip().casefold() == str(truth_val).strip().casefold()


def fields_match_truth(pred_fields, truth, doc_type, is_meta_gt: bool = False, tolerance: float = 0.05):
    if not truth:
        return None

    # Partial ground truth from manifest.json (e.g., sinabis_pdf meta_gt)
    if is_meta_gt:
        pvals = {_norm_text(v) for v in (pred_fields or {}).values() if v not in (None, "")}
        checked = 0
        misses = {}
        for k in ("date", "number", "total", "currency", "issuer"):
            tv = truth.get(k)
            if tv in (None, ""):
                continue
            checked += 1
            if _norm_text(tv) not in pvals:
                misses[k] = tv
        if checked == 0:
            return None
        return len(misses) == 0, misses

    if normalize_document_type(doc_type) == "invoice":
        _, _, p = validate_invoice(pred_fields, tolerance=tolerance)
        _, _, t = validate_invoice(truth, tolerance=tolerance)
        pf, tf = p.get("fields", {}), t.get("fields", {})
        if any(pf.get(k) is None or tf.get(k) is None for k in ("vendor", "date", "subtotal", "tax", "total")):
            return False, None
        if not isinstance(pf["vendor"], str) or not isinstance(tf["vendor"], str):
            return False, None
        if pf["vendor"].casefold() != tf["vendor"].casefold():
            return False, None
        if pf["date"] != tf["date"]:
            return False, None
        ok = all(_numeric_close(pf[k], tf[k], tolerance=tolerance) for k in ("subtotal", "tax", "total"))
        return ok, None

    # Generic evaluation for any non-invoice document type
    for k, tv in truth.items():
        if not _values_match(pred_fields.get(k), tv, tolerance=tolerance):
            return False, None
    return True, None


def evaluate(prediction_path, verification_path, labels_path=None, tolerance: float = 0.05):
    predictions, dup_pred = index_records(load_json(prediction_path))
    verification, dup_ver = index_records(load_json(verification_path))

    if labels_path:
        labels, dup_labels = index_records(load_json(labels_path))
        label_ids = set(labels)
    else:
        labels, dup_labels = {}, []
        label_ids = set(verification)

    pred_ids, ver_ids = set(predictions), set(verification)
    common = sorted(label_ids & ver_ids) if labels_path else sorted(ver_ids)
    missing_predictions = sorted(label_ids - pred_ids) if labels_path else []
    missing_verification = sorted(label_ids - ver_ids) if labels_path else []
    extra_predictions = sorted(pred_ids - label_ids) if labels_path else []

    statuses = Counter()
    review_reasons = Counter()
    abstain_reasons = Counter()
    accepted_correct = 0
    accepted_wrong = 0
    accepted_evaluable = 0
    ground_truth_evaluable = 0
    wrong_accepts = []

    for rid in common:
        label = labels.get(rid, {})
        ver = verification[rid]
        status = ver.get("status", "unknown")
        statuses[status] += 1

        if status == "send_for_review":
            for rs in (ver.get("reasons") or ["none"]):
                review_reasons[rs] += 1
        elif status == "abstain":
            for rs in (ver.get("reasons") or ["none"]):
                abstain_reasons[rs] += 1

        if not labels_path:
            continue

        doc_type = label.get("doc_type") or label.get("document_type") or ver.get("doc_type") or "invoice"
        is_meta_gt = bool(label.get("meta_gt")) and not (
            label.get("ground_truth") or label.get("fields") or label.get("label")
        )
        truth = truth_fields(label)
        pred = prediction_fields(ver) if ver.get("selected_fields") or ver.get("fields") else prediction_fields(predictions.get(rid, {}))

        res = fields_match_truth(pred, truth, doc_type, is_meta_gt=is_meta_gt, tolerance=tolerance)
        if res is not None:
            match, misses = res
            ground_truth_evaluable += 1
            if status == "accept":
                accepted_evaluable += 1
                if match:
                    accepted_correct += 1
                else:
                    accepted_wrong += 1
                    entry = {"doc_id": rid, "doc_type": doc_type, "pred": pred, "truth": truth}
                    if misses:
                        entry["missed_meta_gt"] = misses
                    wrong_accepts.append(entry)

    total = len(common)
    accepted_total = statuses.get("accept", 0)
    review_total = statuses.get("send_for_review", 0)
    abstain_total = statuses.get("abstain", 0)

    denom_accepted = accepted_evaluable if labels_path else 0
    report = {
        "ground_truth_records": len(labels) if labels_path else 0,
        "evaluated_records": total,
        "missing_prediction_ids": missing_predictions,
        "missing_verification_ids": missing_verification,
        "extra_prediction_ids": extra_predictions,
        "duplicate_prediction_ids": dup_pred,
        "duplicate_label_ids": dup_labels,
        "duplicate_verification_ids": dup_ver,
        "status_counts": dict(statuses),
        "coverage_accept_rate": (accepted_total / total) if total else 0.0,
        "accepted_evaluable": accepted_evaluable,
        "accepted_correct": accepted_correct,
        "accepted_wrong": accepted_wrong,
        "accepted_accuracy": (accepted_correct / denom_accepted) if denom_accepted else None,
        "silent_error_rate": (accepted_wrong / denom_accepted) if denom_accepted else None,
        "wrong_accept_rate_over_all": (accepted_wrong / ground_truth_evaluable) if ground_truth_evaluable else 0.0,
        "review_rate": (review_total / total) if total else 0.0,
        "abstain_rate": (abstain_total / total) if total else 0.0,
        "ground_truth_evaluable": ground_truth_evaluable,
        "top_review_reasons": dict(review_reasons.most_common(10)),
        "top_abstain_reasons": dict(abstain_reasons.most_common(10)),
        "wrong_accepts": wrong_accepts,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate verification results against ground truth labels.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSON.")
    parser.add_argument("--labels", required=False, default=None, help="Optional path to ground truth labels JSON or manifest.json.")
    parser.add_argument("--verification", required=True, help="Path to verification results JSON.")
    parser.add_argument("--tolerance", type=float, default=0.05, help="Numeric tolerance.")
    parser.add_argument("--output", required=True, help="Path to write evaluation report JSON.")
    args = parser.parse_args()

    report = evaluate(args.predictions, args.verification, labels_path=args.labels, tolerance=args.tolerance)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
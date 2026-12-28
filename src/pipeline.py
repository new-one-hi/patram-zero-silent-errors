"""Fail-closed selective verification pipeline for invoices and general documents."""
from __future__ import annotations
import re
from pathlib import Path
from rules import (normalize_document_type, validate_document_fields,
                   check_prompt_injection, validate_invoice)
from image_checks import run_image_checks

VALID_STATUSES = {"accept", "send_for_review", "abstain"}

_TRUE_STRINGS = {"checked", "true", "yes", "y", "on", "selected", "1"}
_FALSE_STRINGS = {"unchecked", "false", "no", "n", "off", "unselected", "0"}
_ISO_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})(?::(\d{2}))?$"
)


def _get_pass(prediction, number):
    keys = (f"pass{number}", f"pass_{number}", f"prediction_{number}")
    for key in keys:
        if key in prediction:
            value = prediction[key]
            if isinstance(value, dict):
                return value.get("parsed", value.get("fields", value))
    return None


def _fields(value):
    if not isinstance(value, dict):
        return {}
    candidate = value.get("fields", value)
    return candidate if isinstance(candidate, dict) else {}


def _normalize_general_value(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        return [_normalize_general_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k).strip().lower(): _normalize_general_value(v)
                for k, v in sorted(value.items()) if v not in (None, "", [], {})}
    text = str(value).strip()
    low = text.casefold()
    if low in _TRUE_STRINGS:
        return True
    if low in _FALSE_STRINGS:
        return False
    ts_match = _ISO_TS_RE.match(text)
    if ts_match:
        date_part, hm_part, sec_part = ts_match.groups()
        return f"{date_part}T{hm_part}:{sec_part or '00'}"
    numeric_candidate = re.sub(r"[,$₹€£\s]", "", text)
    if re.fullmatch(r"-?\d+(\.\d+)?", numeric_candidate):
        return float(numeric_candidate)
    return re.sub(r"\s+", " ", text).casefold()


def _values_match(av, bv, tolerance=0.05):
    if isinstance(av, dict) and isinstance(bv, dict):
        shared = set(av) & set(bv)
        if not shared:
            return False
        return all(_values_match(av[k], bv[k], tolerance=tolerance) for k in shared)
    if isinstance(av, bool) or isinstance(bv, bool):
        return av == bv
    if isinstance(av, (int, float)) and isinstance(bv, (int, float)):
        return abs(av - bv) <= max(tolerance, abs(bv) * 0.001)
    return av == bv


def _canonical_for_agreement(fields, doc_type):
    if doc_type == "invoice":
        _, _, normalized = validate_invoice(fields)
        return normalized.get("fields", {})
    return {str(k).strip().lower(): _normalize_general_value(v)
            for k, v in fields.items()
            if v not in (None, "", [], {})}


def fields_agree(pass1, pass2, document_type="unknown", tolerance=0.05):
    doc_type_norm = normalize_document_type(document_type)
    a = _canonical_for_agreement(_fields(pass1), doc_type_norm)
    b = _canonical_for_agreement(_fields(pass2), doc_type_norm)
    if not a or not b:
        return False, ["pass_missing_or_empty"]
    shared_keys = set(a) & set(b)
    if not shared_keys:
        return False, ["no_overlapping_fields"]
    differences = []
    for key in sorted(shared_keys):
        if not _values_match(a[key], b[key], tolerance=tolerance):
            differences.append(f"value_disagreement:{key}")
    return not differences, differences


def decide_document(prediction, image_root=None, image_thresholds=None, tolerance=0.05):
    doc_id = str(prediction.get("doc_id", prediction.get("id", "unknown")))
    doc_type = normalize_document_type(prediction.get("document_type", prediction.get("category", "unknown")))
    pass1 = _get_pass(prediction, 1)
    pass2 = _get_pass(prediction, 2)
    reasons = []
    warnings = []

    if doc_type == "unknown" and isinstance(pass1, dict):
        keys = {str(k).strip().lower() for k in _fields(pass1)}
        if {"subtotal", "tax", "total"} & keys:
            doc_type = "invoice"

    if prediction.get("model_abstained") is True:
        return _result(doc_id, "abstain", ["model_abstained"], doc_type)

    if pass1 is None or pass2 is None:
        return _result(doc_id, "abstain", ["missing_inference_pass"], doc_type)

    raw1 = prediction.get("raw_pass1", prediction.get("pass1_raw", ""))
    raw2 = prediction.get("raw_pass2", prediction.get("pass2_raw", ""))
    injection, injection_reasons = check_prompt_injection(raw1, raw2)
    if injection:
        reasons.extend(injection_reasons)

    image_path = prediction.get("image_path") or prediction.get("image")
    if image_root and image_path:
        candidate = Path(image_path)
        if not candidate.is_absolute():
            candidate = Path(image_root) / candidate
        image_path = candidate
    image_report = run_image_checks(image_path, **(image_thresholds or {})) if image_path else {
        "available": False, "readable": True, "flags": ["image_check_not_run"]
    }
    if not image_report.get("readable", True):
        return _result(doc_id, "abstain", reasons + image_report.get("flags", []), doc_type,
                       image_report=image_report)
    if image_report.get("flags"):
        warnings.extend(image_report["flags"])

    agreement, agreement_reasons = fields_agree(pass1, pass2, doc_type, tolerance=tolerance)
    if not agreement:
        reasons.extend(agreement_reasons)

    selected = _fields(pass1)
    if doc_type == "invoice":
        valid, validation_issues, normalized = validate_document_fields(doc_type, selected, tolerance=tolerance)
        if not valid:
            reasons.extend(validation_issues)
    else:
        non_empty = {k: v for k, v in selected.items() if v not in (None, "", [], {})}
        if not non_empty:
            reasons.append("empty_extraction")
            normalized = {"fields": {}, "mode": "general"}
        else:
            valid, validation_issues, normalized = validate_document_fields(doc_type, selected, tolerance=tolerance)
            if not valid:
                reasons.extend(validation_issues)

    if reasons:
        status = "send_for_review"
    else:
        status = "accept"

    return {
        "doc_id": doc_id, "document_type": doc_type, "status": status,
        "reasons": sorted(set(reasons)), "warnings": sorted(set(warnings)),
        "pass_agreement": agreement, "image_checks": image_report,
        "validation": normalized,
        "selected_fields": selected,
    }


def _result(doc_id, status, reasons, doc_type, image_report=None):
    return {"doc_id": doc_id, "document_type": doc_type, "status": status,
            "reasons": sorted(set(reasons)), "warnings": [],
            "pass_agreement": False, "image_checks": image_report or {},
            "validation": {}, "selected_fields": {}}
"""Document normalization and deterministic validation rules.

Important:
- These rules verify internal consistency, not whether a model read the source correctly.
- Invoice is the only document type eligible for automatic ACCEPT in this starter project.
- Other document types receive structural checks and remain SEND_FOR_REVIEW until
  category-specific ground-truth validation has been implemented and evaluated.
"""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any

DOCUMENT_ALIASES = {
    "invoice": "invoice", "tax_invoice": "invoice", "bill": "invoice",
    "receipt": "invoice", "purchase_invoice": "invoice",
    "bank_statement": "bank_statement", "statement": "bank_statement",
    "land_record": "land_record", "property_record": "land_record",
    "insurance": "insurance", "insurance_document": "insurance",
    "healthcare": "healthcare", "medical_record": "healthcare",
    "marksheet": "marksheet", "transcript": "marksheet",
}

INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?(prior|previous)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+your\s+(prompt|instructions)",
    r"you\s+are\s+now\s+",
    r"output\s+only\s+",
    r"do\s+not\s+follow\s+",
]


def normalize_document_type(value: Any) -> str:
    key = str(value or "unknown").strip().lower().replace(" ", "_").replace("-", "_")
    return DOCUMENT_ALIASES.get(key, key or "unknown")


def is_invoice_type(value: Any) -> bool:
    return normalize_document_type(value) == "invoice"


def to_float(value: Any) -> float | None:
    """Parse common Indian, English, and European monetary formats."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    negative = False
    if s.startswith("(") and s.endswith(")"):
        negative = True
        s = s[1:-1].strip()
    currency = r"(?:₹|Rs\.?|INR|USD|EUR|GBP|ZAR|NAD|ZMW|NGN|KES|[A-Z]{1,2}\$|[$€£¥KR])"
    s = re.sub(rf"^{currency}\s*", "", s, flags=re.I)
    s = re.sub(rf"\s*{currency}$", "", s, flags=re.I)
    s = s.replace(" ", "")
    if s.startswith("-"):
        if negative:
            return None
        negative = True
        s = s[1:]
    elif s.startswith("+"):
        s = s[1:]

    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "," in s:
        if re.fullmatch(r"\d+,\d{1,2}", s):
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")

    if not re.fullmatch(r"\d+(?:\.\d{1,2})?", s):
        return None
    try:
        number = float(s)
    except ValueError:
        return None
    return -number if negative else number


def normalize_date(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    formats = (
        "%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d",
        "%d.%m.%Y", "%d-%b-%Y", "%d-%B-%Y",
        "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y",
    )
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def is_valid_date(value: Any) -> bool:
    return normalize_date(value) is not None


def check_prompt_injection(*texts: Any) -> tuple[bool, list[str]]:
    """Return (detected, reasons). Scans extracted text, not hidden model state."""
    combined = "\n".join(str(t) for t in texts if t is not None).lower()
    hits = [p for p in INJECTION_PATTERNS if re.search(p, combined, re.I)]
    return bool(hits), [f"document_instruction_pattern:{p}" for p in hits]


def _first(mapping: dict, *keys):
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _unwrap_fields(payload: Any) -> dict:
    if not isinstance(payload, dict):
        return {}
    candidate = payload.get("fields", payload)
    return candidate if isinstance(candidate, dict) else {}


def validate_invoice(payload: Any, tolerance: float = 0.05) -> tuple[bool, list[str], dict]:
    fields = _unwrap_fields(payload)
    aliases = {
        "vendor": ("vendor", "vendor_name", "seller", "supplier"),
        "date": ("date", "invoice_date", "bill_date"),
        "subtotal": ("subtotal", "sub_total", "taxable_value"),
        "tax": ("tax", "tax_amount", "gst", "total_tax"),
        "total": ("total", "grand_total", "invoice_total", "amount_due"),
    }
    normalized = {}
    for canonical, names in aliases.items():
        value = _first(fields, *names)
        if canonical == "date":
            normalized[canonical] = normalize_date(value)
        elif canonical in ("subtotal", "tax", "total"):
            normalized[canonical] = to_float(value)
        else:
            normalized[canonical] = str(value).strip() if value is not None else None

    issues = []
    for key in ("vendor", "date", "subtotal", "tax", "total"):
        if normalized[key] is None:
            issues.append(f"missing_or_invalid_{key}")
    if normalized["vendor"] is not None and len(normalized["vendor"]) < 2:
        issues.append("vendor_too_short")

    for key in ("subtotal", "tax", "total"):
        val = normalized[key]
        if val is not None and val < 0:
            issues.append(f"negative_{key}")

    arithmetic_ok = False
    if all(normalized[k] is not None for k in ("subtotal", "tax", "total")):
        expected = normalized["subtotal"] + normalized["tax"]
        arithmetic_ok = abs(expected - normalized["total"]) <= max(tolerance, abs(normalized["total"]) * 0.001)
        if not arithmetic_ok:
            issues.append("subtotal_tax_total_mismatch")
    normalized["arithmetic_ok"] = arithmetic_ok
    normalized["fields"] = {k: normalized[k] for k in ("vendor", "date", "subtotal", "tax", "total")}
    return not issues, issues, normalized


def validate_non_invoice(document_type: str, payload: Any) -> tuple[bool, list[str], dict]:
    """Lightweight structural checks only. Never enough for automatic acceptance."""
    fields = _unwrap_fields(payload)
    issues = []
    if not fields:
        issues.append("missing_extracted_fields")
    nonempty = {str(k): v for k, v in fields.items() if v not in (None, "", [], {})}
    if not nonempty:
        issues.append("all_fields_empty")
    if document_type == "bank_statement":
        tx = _first(fields, "transactions", "transaction_list", "entries")
        if tx is not None and not isinstance(tx, list):
            issues.append("transactions_not_list")
        for key in ("opening_balance", "closing_balance"):
            val = _first(fields, key)
            if val is not None and to_float(val) is None:
                issues.append(f"invalid_{key}")
    elif document_type == "marksheet":
        marks = _first(fields, "marks", "subjects", "subject_marks")
        if marks is not None and not isinstance(marks, (list, dict)):
            issues.append("marks_structure_invalid")
    elif document_type == "land_record":
        area = _first(fields, "area", "land_area", "extent")
        if area is not None and not str(area).strip():
            issues.append("empty_land_area")
    elif document_type == "insurance":
        policy = _first(fields, "policy_number", "policy_no")
        if policy is not None and not str(policy).strip():
            issues.append("empty_policy_number")
    elif document_type == "healthcare":
        if not nonempty:
            issues.append("no_healthcare_content")
    return not issues, issues, {"fields": nonempty, "structural_only": True}


def validate_fields(payload: Any, tolerance: float = 0.05):
    """Compatibility helper retained for earlier pipeline code."""
    return validate_invoice(payload, tolerance)


def validate_document_fields(document_type: Any, payload: Any, tolerance: float = 0.05):
    doc_type = normalize_document_type(document_type)
    if doc_type == "invoice":
        return validate_invoice(payload, tolerance)
    return validate_non_invoice(doc_type, payload)
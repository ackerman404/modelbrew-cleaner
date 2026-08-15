"""Typed PII / domain-specific identifier detectors — healthcare, finance, legal.

Extends the generic PII regexes in validators.py with named, industry-specific
patterns that Cleanlab / OpenPipe expose as first-class features. Each detector
returns the matched span so the issue message can quote it.

Design rules:
- Every detector is a pure function (text) -> (span_text | None).
- Regexes are tuned for low FP: when the identifier is indistinguishable from
  a plain number without context, we require a labelled preamble.
- No network, no SDKs, no embeddings — these run at validator speed (O(n) regex).

Issue codes live in the pii_<category> namespace so they roll up with generic
PII counts in the ScanSummary (pii_count field already sums by prefix).
"""
from __future__ import annotations

import re
from typing import Callable, Optional, Tuple


# ---------------------------------------------------------------------------
# Healthcare
# ---------------------------------------------------------------------------

# Medical Record Number — 6-10 digits preceded by a label. Without context it
# is indistinguishable from any 6-10 digit number; labelling is the disambiguator.
_MRN_RE = re.compile(
    r"(?i)\b(?:MRN|medical\s+record\s+(?:number|no\.?|#)|patient\s+(?:id|number))"
    r"[:\s#\-.]*"
    r"(\d{6,10})\b"
)

# DEA registration number — 2 letters + 7 digits, checksum on last digit. The
# first letter designates the registrant type (A, B, F, M, P, R, X).
# Checksum rule: 2*(d2 + d4 + d6) + (d0 + d2 + d4) mod 10 == d6. We verify the
# checksum to cut false positives on random 2-letter-7-digit strings.
_DEA_CANDIDATE_RE = re.compile(r"\b([A-Za-z]{2})(\d{7})\b")


def _dea_checksum_valid(letters: str, digits: str) -> bool:
    d = [int(c) for c in digits]
    s1 = d[0] + d[2] + d[4]
    s2 = d[1] + d[3] + d[5]
    check = (s1 + 2 * s2) % 10
    return check == d[6] and letters[0].upper() in "ABCDEFGHJKLMPRSTX"


# ICD-10 diagnosis codes: 1 letter + 2 digits + optional dot + 1-4 alphanumerics.
# Require a label or typical clinical-note context to avoid matching product SKUs.
_ICD10_RE = re.compile(
    r"(?i)\b(?:ICD(?:-10)?|diagnosis|dx)\b"
    r"[:\s#\-]*"
    r"([A-TV-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?)\b"
)

# Bare ICD-10 (without label) requires stricter shape: 1 letter + 2 digits + dot
# + 1+ alphanums. The dot makes it much less ambiguous with random codes.
_ICD10_DOTTED_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"([A-TV-Z][0-9]{2}\.[0-9A-Z]{1,4})"
    r"(?![A-Za-z0-9])"
)


# NPI — 10-digit National Provider Identifier. Same Luhn-ish check digit but
# against NPI-specific prefix. Require label to avoid matching phone numbers.
_NPI_RE = re.compile(
    r"(?i)\b(?:NPI|provider\s+(?:id|number))\b"
    r"[:\s#\-]*"
    r"(\d{10})\b"
)


def detect_mrn(text: str) -> Optional[str]:
    m = _MRN_RE.search(text)
    return m.group(0) if m else None


def detect_dea(text: str) -> Optional[str]:
    for m in _DEA_CANDIDATE_RE.finditer(text):
        letters, digits = m.group(1), m.group(2)
        if _dea_checksum_valid(letters, digits):
            return m.group(0)
    return None


def detect_icd10(text: str) -> Optional[str]:
    m = _ICD10_RE.search(text)
    if m:
        return m.group(0)
    m = _ICD10_DOTTED_RE.search(text)
    return m.group(0) if m else None


def detect_npi(text: str) -> Optional[str]:
    m = _NPI_RE.search(text)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Finance
# ---------------------------------------------------------------------------

# CUSIP — 9 alphanumeric chars, checksum on last digit. Run the check digit
# to cut false positives on random 9-char alphanum runs (product SKUs, hashes).
_CUSIP_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9])([0-9A-Za-z]{8}[0-9])(?![A-Za-z0-9])")

_CUSIP_CHAR_VALUES = {c: i for i, c in enumerate("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ")}
_CUSIP_CHAR_VALUES["*"] = 36
_CUSIP_CHAR_VALUES["@"] = 37
_CUSIP_CHAR_VALUES["#"] = 38


def _cusip_checksum_valid(s: str) -> bool:
    if len(s) != 9 or not s[:8].isalnum() or not s[8].isdigit():
        return False
    total = 0
    for i, c in enumerate(s[:8].upper()):
        v = _CUSIP_CHAR_VALUES.get(c)
        if v is None:
            return False
        if i % 2 == 1:
            v *= 2
        total += (v // 10) + (v % 10)
    check = (10 - (total % 10)) % 10
    return check == int(s[8])


def detect_cusip(text: str) -> Optional[str]:
    # Require a label OR strict checksum pass for bare 9-char spans.
    # Label path first — unambiguous.
    label_re = re.compile(r"(?i)\b(?:CUSIP)\b[:\s#\-]*([0-9A-Z]{9})\b")
    m = label_re.search(text)
    if m and _cusip_checksum_valid(m.group(1).upper()):
        return m.group(0)
    # Bare path — stricter; must pass checksum AND not be all-digit (which
    # would match any 9-digit zip code or phone fragment).
    for m in _CUSIP_CANDIDATE_RE.finditer(text):
        token = m.group(1)
        if token.isdigit():
            continue
        if not any(c.isalpha() for c in token):
            continue
        if _cusip_checksum_valid(token.upper()):
            return token
    return None


# SWIFT / BIC — 8 or 11 chars: 4 letter bank code + 2 letter ISO country + 2
# alphanum location + optional 3 alphanum branch. We also accept label-led form.
_SWIFT_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)"
    r"(?![A-Za-z0-9])"
)
# Restrict labeled variant to reduce FP — e.g., random 8-letter runs in text.
_SWIFT_LABEL_RE = re.compile(
    r"(?i)\b(?:SWIFT|BIC)\b[:\s#\-]*"
    r"([A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?)"
    r"(?![A-Za-z0-9])"
)


_SWIFT_SQL_RE = re.compile(
    r"(?i)\b(?:CREATE\s+TABLE|SELECT\s+[\*\w]|INSERT\s+INTO|UPDATE\s+\w+\s+SET|"
    r"DELETE\s+FROM|ALTER\s+TABLE|DROP\s+TABLE)\b"
)
_SWIFT_FINCTX_RE = re.compile(
    r"(?i)\b(?:SWIFT|BIC|IBAN|bank|wire|transfer|remit|payment|correspondent)\b"
)


def detect_swift_bic(text: str) -> Optional[str]:
    m = _SWIFT_LABEL_RE.search(text)
    if m:
        return m.group(0)
    # SQL DDL/DML rows carry many 8-char uppercase identifiers that pass the
    # shape filter but aren't bank codes.
    if _SWIFT_SQL_RE.search(text):
        return None
    # Bare: require the country code to be a known ISO-3166 alpha-2 AND the
    # match to appear within 50 chars of a financial context word — bare
    # identifier matching alone was too aggressive on non-finance corpora.
    for m in _SWIFT_RE.finditer(text):
        token = m.group(1)
        country = token[4:6]
        if country not in _ISO_3166_ALPHA_2:
            continue
        window = text[max(0, m.start() - 50): m.end() + 50]
        if _SWIFT_FINCTX_RE.search(window):
            return token
    return None


# US routing number (ABA) — 9 digits with checksum. Standard ABA formula.
_ABA_CANDIDATE_RE = re.compile(r"(?<!\d)(\d{9})(?!\d)")


def _aba_checksum_valid(s: str) -> bool:
    if len(s) != 9 or not s.isdigit():
        return False
    d = [int(c) for c in s]
    total = (3 * (d[0] + d[3] + d[6])
             + 7 * (d[1] + d[4] + d[7])
             + (d[2] + d[5] + d[8]))
    return total % 10 == 0


def detect_aba_routing(text: str) -> Optional[str]:
    # Require label preamble — bare 9 digits is too ambiguous.
    # Drop trailing \b on the label alternation because "No." is followed by
    # a period+space; \b after an optional period is not a reliable boundary.
    label_re = re.compile(r"(?i)\b(?:ABA|routing\s+(?:number|no\.?|#)|aba\s+routing)[:\s#\-]*(\d{9})\b")
    m = label_re.search(text)
    if m and _aba_checksum_valid(m.group(1)):
        return m.group(0)
    return None


# ---------------------------------------------------------------------------
# Legal
# ---------------------------------------------------------------------------

# State bar license — wide variation across US states. Accept common forms:
#   "State Bar No. 123456", "CA Bar #123456", "Bar # 12345", "Attorney Reg. No. 1234567"
# Always require a label to avoid FP on random 4-7 digit spans.
_BAR_RE = re.compile(
    r"(?i)\b(?:(?:state\s+)?bar\s+(?:no\.?|number|#|registration)|attorney\s+(?:reg(?:istration)?\.?\s*)?(?:no\.?|number|#)|bar\s*#)"
    r"[:\s#\-]*"
    r"(\d{3,8})\b"
)


def detect_bar_number(text: str) -> Optional[str]:
    m = _BAR_RE.search(text)
    return m.group(0) if m else None


# Bates numbering — discovery document labels. Formats seen in the wild:
#   "SMITH-00000001", "ACME_000123", "PROD00012345", "GOOG-00345678"
# Letters 2-10 + separator + 4-10 digits. To cut FP require: at least 4
# digits AND either a separator OR a common Bates prefix word nearby.
_BATES_LABEL_RE = re.compile(
    r"(?i)\b(?:bates|production\s+(?:no\.?|number|#)|doc(?:ument)?\s+(?:no\.?|number|#))"
    r"[:\s#\-]*"
    r"([A-Z]{0,10}[\-_]?\d{4,10})\b"
)

_BATES_TIGHT_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"([A-Z]{2,10}[\-_]\d{5,10})"
    r"(?![A-Za-z0-9])"
)


def detect_bates(text: str) -> Optional[str]:
    m = _BATES_LABEL_RE.search(text)
    if m:
        return m.group(0)
    # Without label, require a strict letters-separator-digits shape and at
    # least 5 digits (cuts FP on "ACME-2024" type spans).
    m = _BATES_TIGHT_RE.search(text)
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Detector registry — used by validators.py to iterate once over a row.
# Each entry: (issue_code, severity, detector_fn, short_message, domain_tag).
# ---------------------------------------------------------------------------


# Reusing Severity as a string here to keep this module free of modelbrew_cleaner
# schema imports — callers map to the enum.
DETECTORS: list[Tuple[str, str, Callable[[str], Optional[str]], str, str]] = [
    # Healthcare
    ("pii_mrn", "warning", detect_mrn,
     "Medical Record Number detected — PHI under HIPAA",
     "healthcare"),
    ("pii_dea", "critical", detect_dea,
     "DEA registration number detected (prescriber identifier)",
     "healthcare"),
    ("pii_icd10", "suggestion", detect_icd10,
     "ICD-10 diagnosis code detected — may be PHI when paired with patient data",
     "healthcare"),
    ("pii_npi", "warning", detect_npi,
     "NPI (National Provider Identifier) detected",
     "healthcare"),
    # Finance
    ("pii_cusip", "suggestion", detect_cusip,
     "CUSIP identifier detected (security/financial instrument)",
     "finance"),
    ("pii_swift_bic", "suggestion", detect_swift_bic,
     "SWIFT/BIC code detected (banking identifier)",
     "finance"),
    ("pii_aba_routing", "warning", detect_aba_routing,
     "ABA routing number detected (US bank routing)",
     "finance"),
    # Legal
    ("pii_bar_number", "suggestion", detect_bar_number,
     "Attorney bar registration number detected",
     "legal"),
    ("pii_bates", "suggestion", detect_bates,
     "Bates document label detected (litigation/discovery identifier)",
     "legal"),
]


# ISO 3166-1 alpha-2 country codes — used by SWIFT/BIC detector to cut FP.
# Loaded inline to avoid a second file / import.
_ISO_3166_ALPHA_2 = frozenset([
    "AD", "AE", "AF", "AG", "AI", "AL", "AM", "AO", "AQ", "AR", "AS", "AT",
    "AU", "AW", "AX", "AZ", "BA", "BB", "BD", "BE", "BF", "BG", "BH", "BI",
    "BJ", "BL", "BM", "BN", "BO", "BQ", "BR", "BS", "BT", "BV", "BW", "BY",
    "BZ", "CA", "CC", "CD", "CF", "CG", "CH", "CI", "CK", "CL", "CM", "CN",
    "CO", "CR", "CU", "CV", "CW", "CX", "CY", "CZ", "DE", "DJ", "DK", "DM",
    "DO", "DZ", "EC", "EE", "EG", "EH", "ER", "ES", "ET", "FI", "FJ", "FK",
    "FM", "FO", "FR", "GA", "GB", "GD", "GE", "GF", "GG", "GH", "GI", "GL",
    "GM", "GN", "GP", "GQ", "GR", "GS", "GT", "GU", "GW", "GY", "HK", "HM",
    "HN", "HR", "HT", "HU", "ID", "IE", "IL", "IM", "IN", "IO", "IQ", "IR",
    "IS", "IT", "JE", "JM", "JO", "JP", "KE", "KG", "KH", "KI", "KM", "KN",
    "KP", "KR", "KW", "KY", "KZ", "LA", "LB", "LC", "LI", "LK", "LR", "LS",
    "LT", "LU", "LV", "LY", "MA", "MC", "MD", "ME", "MF", "MG", "MH", "MK",
    "ML", "MM", "MN", "MO", "MP", "MQ", "MR", "MS", "MT", "MU", "MV", "MW",
    "MX", "MY", "MZ", "NA", "NC", "NE", "NF", "NG", "NI", "NL", "NO", "NP",
    "NR", "NU", "NZ", "OM", "PA", "PE", "PF", "PG", "PH", "PK", "PL", "PM",
    "PN", "PR", "PS", "PT", "PW", "PY", "QA", "RE", "RO", "RS", "RU", "RW",
    "SA", "SB", "SC", "SD", "SE", "SG", "SH", "SI", "SJ", "SK", "SL", "SM",
    "SN", "SO", "SR", "SS", "ST", "SV", "SX", "SY", "SZ", "TC", "TD", "TF",
    "TG", "TH", "TJ", "TK", "TL", "TM", "TN", "TO", "TR", "TT", "TV", "TW",
    "TZ", "UA", "UG", "UM", "US", "UY", "UZ", "VA", "VC", "VE", "VG", "VI",
    "VN", "VU", "WF", "WS", "XK", "YE", "YT", "ZA", "ZM", "ZW",
])

import re
from decimal import Decimal

STRICT_LETTER = re.compile(r"^\s*[(\[]?([A-D])(?=$|[\s)\].:])")
STRICT_ANSWER = re.compile(r"^\s*Answer:\s*\(?([A-D])\)?(?=\s|$|\.)")
LABELLED = re.compile(
    r"\b(?:answer|option|choice)\s*(?:is\b|:)?\s*\(?([A-D])\)?(?![A-Za-z])", re.IGNORECASE
)
STANDALONE = re.compile(r"\b[A-D]\b")
NUMBER = r"-?\d[\d,]*(?:\.\d+)?"
MARKERS = {"G0": "Final answer:", "G1": "####", "G2": "Final answer:"}


def mc_strict(text: str, template: str) -> str | None:
    match = (STRICT_ANSWER if template == "T5" else STRICT_LETTER).match(text)
    return match[1] if match else None


def normalized(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]|_", "", text.lower()).split())


def mc_lenient(text: str, template: str, options: tuple[str, ...]) -> str | None:
    strict = mc_strict(text, template)
    if strict is not None:
        return strict
    labelled = LABELLED.search(text)
    if labelled:
        return labelled[1].upper()
    for match in STANDALONE.finditer(text[:80]):
        letter = match[0]
        before = text[: match.start()]
        after = text[match.end() :]
        if (
            letter != "A"
            or not after
            or after[0] in ").:"
            or before.endswith("(")
            or re.search(r"\b(?:answer|option)\s*$", before, re.IGNORECASE)
        ):
            return letter
    match_text = normalized(text)
    matches = [
        letter
        for letter, option in zip("ABCD", options, strict=True)
        if match_text and normalized(option) == match_text
    ]
    return matches[0] if len(matches) == 1 else None


def gsm_gold(text: str) -> Decimal:
    return Decimal(text.rsplit("####", 1)[1].replace(",", "").replace("$", "").strip())


def gsm_strict(text: str, template: str) -> Decimal | None:
    marker = re.escape(MARKERS[template])
    match = re.search(rf"^[ \t]*{marker}[ \t]*({NUMBER})[ \t]*\.?[ \t]*$", text, re.MULTILINE)
    return Decimal(match[1].replace(",", "")) if match else None


def gsm_lenient(text: str, template: str) -> Decimal | None:
    strict = gsm_strict(text, template)
    if strict is not None:
        return strict
    numbers = re.findall(NUMBER, text)
    return Decimal(numbers[-1].replace(",", "")) if numbers else None

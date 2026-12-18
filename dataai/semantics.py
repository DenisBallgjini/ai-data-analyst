"""Resolve field labels once, keeping the original names in executable plans."""

import re
from collections import defaultdict
from dataclasses import dataclass

from dataai.conditional import Clarify

# Optional vocabulary, not execution rules. A phrase only binds when exactly
# one compatible column is available. Exact headers always take precedence.
GLOSSARY = {
    "hwy": ["highway", "highway mpg", "highway mileage", "highway fuel economy"],
    "cty": ["city mpg", "city mileage", "city fuel economy", "city"],
    "displ": ["engine displacement", "displacement", "engine size"],
    "cyl": ["cylinder", "cylinders", "number of cylinders"],
    "drv": ["drive type", "drivetrain"],
    "trans": ["transmission"],
    "qty": ["quantity", "units"],
    "quantity": ["units sold", "units"],
    "amt": ["amount"],
    "rev": ["revenue"],
    "dept": ["department"],
    "temp": ["temperature"],
    "duration": ["elapsed time"],
    "dep_delay": ["departure delay"],
    "arr_delay": ["arrival delay"],
    "yr": ["year"],
    "price": ["selling price"],
    "sku": ["product code"],
}
UNITS = {
    "mm": "millimeters",
    "cm": "centimeters",
    "kg": "kilograms",
    "g": "grams",
    "ms": "milliseconds",
    "sec": "seconds",
    "usd": "dollars",
    "km": "kilometers",
}
SMALL = {
    n: str(i) for i, n in enumerate("zero one two three four five six seven eight nine ten".split())
}


@dataclass
class Resolution:
    text: str
    bindings: dict[str, str]


def vocabulary(metadata):
    vocab = defaultdict(set)
    for name in metadata:
        parts = name.split("_")
        terms = {name, " ".join(parts), *GLOSSARY.get(name, [])}
        if len(parts) > 1 and parts[-1] in UNITS:
            base = " ".join(parts[:-1])
            terms.update((base, base + " in " + parts[-1], base + " in " + UNITS[parts[-1]]))
        for term in terms:
            vocab[term].add(name)
            if not term.endswith("s"):
                plural = term[:-1] + "ies" if term.endswith("y") else term + "s"
                vocab[plural].add(name)
    for name in metadata:
        vocab[name] = {name}
    return vocab


def resolve(question, metadata):
    text = " ".join(question.casefold().split()).rstrip("?.")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"[$€£](?=\d)", "", text)
    text = re.sub(r"\b(" + "|".join(SMALL) + r")\b", lambda m: SMALL[m[1]], text)
    vocab = vocabulary(metadata)
    bindings = {}

    def replace(m):
        fields = vocab[m[0]]
        if len(fields) != 1:
            raise Clarify(f"Specify the field for {m[0][:50]}: " + ", ".join(sorted(fields))[:190])
        field = next(iter(fields))
        if field != m[0]:
            bindings[m[0]] = field
        return field

    pattern = (
        r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(vocab, key=len, reverse=True))) + r")(?!\w)"
    )
    return Resolution(re.sub(pattern, replace, text), bindings)

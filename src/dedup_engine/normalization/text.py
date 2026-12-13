"""Text hygiene, missing-value protection and structured value splitting."""
import re
import unicodedata

from dedup_engine.config.global_config import INVALID_VALUES


def text_hygiene(value):
    return " ".join(
        unicodedata.normalize("NFKC", str(value))
        .lower().split()
    )


def is_missing(value):
    if value is None:
        return True

    if isinstance(value, (dict, list, tuple)):
        return True

    text = text_hygiene(value)

    return (
        text in INVALID_VALUES
        or bool(re.fullmatch(r"[-–—\s]+", text))
    )


# ==================================================
# 2. VALUE SPLITTING
# ==================================================

def split_value(value):
    text = str(value).strip()

    parts = []
    current = []
    depth = 0

    for i, char in enumerate(text):
        if char in "([{":
            depth += 1

        elif char in ")]}":
            depth = max(0, depth - 1)

        decimal_comma = (
            char == ","
            and i > 0
            and i + 1 < len(text)
            and text[i - 1].isdigit()
            and text[i + 1].isdigit()
        )

        if (
            char in ",;"
            and depth == 0
            and not decimal_comma
        ):
            parts.append("".join(current).strip())
            current = []
        else:
            current.append(char)

    if depth != 0:
        return [text], False

    parts.append("".join(current).strip())
    parts = [p for p in parts if p]

    return parts, len(parts) > 1



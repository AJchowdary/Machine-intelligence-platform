"""Robust CSV reading.

Industrial data exports are not uniform. A file from a German or Italian plant
is very often semicolon-separated with comma decimals -- "240,5;60,2;1,18" --
because that is what Excel writes in those locales.

Read that with pandas' defaults and you get ONE text column containing the whole
line. The row count looks right, every sensor disappears, and the app reports
"0 usable numeric channels" on a perfectly good file. That is a confusing
failure, and it is entirely avoidable.

This module tries the plausible dialects and keeps whichever yields the most
usable numeric columns.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

# Ordered by how common they are in industrial exports.
DIALECTS: list[tuple[str, str | None]] = [
    (",", None),      # standard
    (";", ","),       # European: semicolon separator, comma decimal
    (";", None),      # semicolon separator, dot decimal
    ("\t", None),     # tab
    ("\t", ","),      # tab with comma decimal
    ("|", None),      # pipe
]


@dataclass
class ReadResult:
    frame: pd.DataFrame
    separator: str
    decimal: str
    numeric_columns: int
    note: str = ""

    @property
    def dialect_label(self) -> str:
        sep = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(
            self.separator, repr(self.separator)
        )
        dec = "comma decimals" if self.decimal == "," else "dot decimals"
        return f"{sep}-separated, {dec}"


def read_table(source: str | Path | bytes | io.BytesIO) -> ReadResult:
    """Read a CSV, working out its dialect from the data.

    Scored on the number of columns that come back genuinely numeric, because
    that is what the analysis needs. A wrong separator produces one text column
    and scores zero, so the right dialect wins on its own merits.
    """
    raw = _to_bytes(source)
    best: ReadResult | None = None

    for sep, decimal in DIALECTS:
        try:
            kwargs = {"sep": sep, "engine": "python"}
            if decimal:
                kwargs["decimal"] = decimal
            frame = pd.read_csv(io.BytesIO(raw), **kwargs)
        except Exception:
            continue

        if frame.empty or frame.shape[1] < 2:
            continue

        numeric = sum(
            1 for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c])
            or pd.to_numeric(frame[c], errors="coerce").notna().mean() > 0.9
        )
        # Report the decimal mark actually observed, not the one we passed --
        # a ';'-separated file with dot decimals parses fine under decimal=','
        # and would otherwise be mislabelled.
        observed_decimal = decimal or "."
        if decimal == ",":
            sample = frame.select_dtypes(include="object").head(50).to_string()
            if "," not in sample and not any(
                "," in str(v) for v in frame.head(50).values.ravel()
            ):
                observed_decimal = "."
        candidate = ReadResult(frame, sep, observed_decimal, numeric)

        if best is None or numeric > best.numeric_columns:
            best = candidate
        # A comma-separated file with plenty of numeric columns is the common
        # case; stop early rather than second-guessing it.
        if sep == "," and numeric >= max(frame.shape[1] - 2, 2):
            break

    if best is None:
        raise ValueError(
            "Could not parse this file as a table. Tried comma, semicolon, tab "
            "and pipe separators."
        )

    if best.separator != ",":
        best.note = (
            f"Detected a {best.dialect_label} file. Read with the standard comma "
            f"dialect it would have produced a single text column and no usable "
            f"sensors."
        )

    # Columns read as text that are actually numeric -- a stray unit suffix or a
    # thousands separator will do this.
    coerced = []
    for c in best.frame.columns:
        if pd.api.types.is_numeric_dtype(best.frame[c]):
            continue
        as_num = pd.to_numeric(
            best.frame[c].astype(str).str.replace(r"[^\d\.\-eE,]", "", regex=True)
                                     .str.replace(",", ".", regex=False),
            errors="coerce",
        )
        if as_num.notna().mean() > 0.95:
            best.frame[c] = as_num
            coerced.append(str(c))
    if coerced:
        # Recount: these columns are numeric now.
        best.numeric_columns = sum(
            1 for c in best.frame.columns if pd.api.types.is_numeric_dtype(best.frame[c])
        )
        best.note += (
            f" Converted {len(coerced)} text column(s) to numbers: "
            f"{', '.join(coerced[:4])}{'...' if len(coerced) > 4 else ''}."
        )

    return best


def _to_bytes(source: str | Path | bytes | io.BytesIO) -> bytes:
    if isinstance(source, bytes):
        return source
    if isinstance(source, io.BytesIO):
        return source.getvalue()
    return Path(source).read_bytes()


if __name__ == "__main__":
    cases = {
        "standard comma": b"a,b,c\n1.5,2.5,x\n3.5,4.5,y\n",
        "European": b"a;b;c\n1,5;2,5;x\n3,5;4,5;y\n",
        "semicolon dot": b"a;b;c\n1.5;2.5;x\n3.5;4.5;y\n",
        "tab": b"a\tb\tc\n1.5\t2.5\tx\n3.5\t4.5\ty\n",
        "units in cells": b"a,b\n1.5 bar,2.5 C\n3.5 bar,4.5 C\n",
    }
    for name, payload in cases.items():
        r = read_table(payload)
        print(f"  {name:<18} sep={r.separator!r:<5} numeric={r.numeric_columns} "
              f"cols={list(r.frame.columns)}")
        if r.note:
            print(f"  {'':18} {r.note[:90]}")

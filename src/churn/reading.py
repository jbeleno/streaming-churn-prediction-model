"""Read a customers table the way spreadsheets and other programs export it."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import IO

import pandas as pd

from churn.schema import ID, SchemaError


def read_customers(source: Path | IO[bytes]) -> pd.DataFrame:
    """Read a CSV; raise ``SchemaError`` when the file is something else.

    A spreadsheet set to Spanish separates with ``;`` and writes decimals with a comma.
    """
    content = source.read_bytes() if isinstance(source, Path) else source.read()
    try:
        text = content.decode("utf-8-sig")
        header = text.partition("\n")[0]
        separator = ";" if header.count(";") > header.count(",") else ","
        decimal = "," if separator == ";" and re.search(r"\d,\d", text) else "."
        # As a number, the id 007 would come back as 7.
        return pd.read_csv(
            io.StringIO(text), sep=separator, decimal=decimal, dtype={ID: "str"}, low_memory=False
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise SchemaError(["no es un CSV en UTF-8"]) from error

"""Post-processing of the chart model's text output into a table."""

from __future__ import annotations

import re
from dataclasses import dataclass


def _row_cells(row: str) -> list[str]:
    return row.strip().strip("|").split("|")


def fix_header(md: str) -> str:
    """Restore the missing top-left corner cell of matrix-style tables.

    Some chart models drop the corner cell, leaving the header (and the
    separator row) one column short of the widest data row. If header or
    separator are exactly one cell short, prepend an empty leading cell.
    Data rows are never modified.
    """
    out: list[str] = []
    block: list[str] = []

    def flush() -> None:
        nonlocal block
        if len(block) >= 2:
            maxc = max(len(_row_cells(r)) for r in block)
            for i in range(min(2, len(block))):  # header and separator only
                if len(_row_cells(block[i])) == maxc - 1:
                    block[i] = "| " + block[i].lstrip()
        out.extend(block)
        block = []

    for line in md.split("\n"):
        if "|" in line:
            block.append(line)
        else:
            flush()
            out.append(line)
    flush()
    return "\n".join(out)


def _is_sep_row(line: str) -> bool:
    return set(line.replace("|", "").replace(" ", "")) <= {"-", ":"} and "-" in line


def pipe_normalize(text: str) -> str:
    """Normalize pipe-separated model output into a renderable table.

    Strips code fences, drops lines without a pipe, balances the outer
    pipes and inserts a separator row after the header if missing.
    """
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", text.strip()).strip()
    lines = [l for l in (line.strip() for line in t.splitlines()) if l and "|" in l]
    if not lines:
        return t

    def norm(l: str) -> str:
        return "| " + " | ".join(c.strip() for c in l.strip().strip("|").split("|")) + " |"

    rows = [norm(l) for l in lines]
    if len(rows) >= 2 and _is_sep_row(rows[1]):
        return "\n".join(rows)
    ncol = rows[0].count("|") - 1
    sep = "| " + " | ".join(["---"] * max(ncol, 1)) + " |"
    return "\n".join([rows[0], sep] + rows[1:])


def _markdown(raw: str) -> str:
    """The normalized Markdown table for `raw`, or "" when it holds no table."""
    md = pipe_normalize(fix_header(raw))
    if not any("|" in line for line in md.splitlines()):
        return ""
    return md


def _table_rows(markdown: str) -> tuple[tuple[str, ...], ...]:
    """Cells of every table line of `markdown`, separator rows left out."""
    rows = []
    for line in markdown.splitlines():
        if "|" not in line or _is_sep_row(line):
            continue
        # Whitespace surrounding a Markdown delimiter is structural, not data.
        rows.append(tuple(cell.strip() for cell in line.strip().strip("|").split("|")))
    return tuple(rows)


@dataclass(frozen=True)
class ChartTable:
    """
    The table recognized in one chart image.

    rows : the table cells as strings, header row first.  Empty when the model
           did not return a table.
    raw  : the decoded model output, stripped.
    """
    rows: tuple[tuple[str, ...], ...]
    raw: str

    def to_markdown(self) -> str:
        """Return the table as a Markdown pipe table, or "" if there is none."""
        return _markdown(self.raw)


def _table_from_raw(raw: str) -> ChartTable:
    """Build a ChartTable from the model's decoded output."""
    raw = raw.strip()
    return ChartTable(rows=_table_rows(_markdown(raw)), raw=raw)

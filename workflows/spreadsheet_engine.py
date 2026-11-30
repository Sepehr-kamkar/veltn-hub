"""Spreadsheet & Data Workflows: CSV/XLSX multi-sheet import, join, dedup, grouping, charts, and export."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional



@dataclass
class SheetData:
    name: str
    headers: list[str]
    rows: list[dict[str, Any]]
    missing_counts: dict[str, int]
    invalid_numeric_counts: dict[str, int]


class MissingSpreadsheetDependencyError(RuntimeError):
    pass


def _require_openpyxl():
    try:
        import openpyxl
        from openpyxl.chart import BarChart, Reference
        return openpyxl, BarChart, Reference
    except ImportError as exc:
        raise MissingSpreadsheetDependencyError(f"Missing optional spreadsheet dependency ({exc.name}). Install with: pip install omniedge-nexus[spreadsheets]") from exc


class SpreadsheetEngine:
    """Deterministic CSV and multi-sheet XLSX processor with explicit null/duplicate accounting."""

    def __init__(self, max_rows: int = 100000) -> None:
        self.max_rows = max_rows

    def load_file(self, path: Path) -> dict[str, SheetData]:
        if not path.exists():
            raise FileNotFoundError(f"Spreadsheet not found: {path}")
        ext = path.suffix.lower()
        if ext == ".csv":
            return {"Sheet1": self._load_csv(path)}
        if ext == ".xlsx":
            return self._load_xlsx(path)
        raise ValueError(f"Unsupported spreadsheet format: {ext}")

    def _load_csv(self, path: Path) -> SheetData:
        text = None
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise ValueError("Unable to decode CSV encoding.")
        reader = csv.DictReader(text.splitlines())
        headers = list(reader.fieldnames or [])
        rows: list[dict[str, Any]] = []
        missing = {h: 0 for h in headers}
        for idx, r in enumerate(reader):
            if idx >= self.max_rows:
                break
            clean: dict[str, Any] = {}
            for h in headers:
                val = r.get(h)
                if val is None or str(val).strip() == "":
                    missing[h] += 1
                    clean[h] = None
                else:
                    clean[h] = self._coerce(val)
            rows.append(clean)
        return SheetData(name="Sheet1", headers=headers, rows=rows, missing_counts=missing, invalid_numeric_counts={})

    def _load_xlsx(self, path: Path) -> dict[str, SheetData]:
        openpyxl, _, _ = _require_openpyxl()
        wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
        sheets: dict[str, SheetData] = {}
        try:
            for name in wb.sheetnames:
                ws = wb[name]
                it = ws.iter_rows(values_only=True)
                try:
                    raw_headers = next(it)
                except StopIteration:
                    sheets[name] = SheetData(name=name, headers=[], rows=[], missing_counts={}, invalid_numeric_counts={})
                    continue
                headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(raw_headers)]
                missing = {h: 0 for h in headers}
                rows: list[dict[str, Any]] = []
                for idx, raw_row in enumerate(it):
                    if idx >= self.max_rows:
                        break
                    clean: dict[str, Any] = {}
                    for i, h in enumerate(headers):
                        val = raw_row[i] if i < len(raw_row) else None
                        if val is None or str(val).strip() == "":
                            missing[h] += 1
                            clean[h] = None
                        else:
                            clean[h] = self._coerce(val)
                    rows.append(clean)
                sheets[name] = SheetData(name=name, headers=headers, rows=rows, missing_counts=missing, invalid_numeric_counts={})
        finally:
            wb.close()
        return sheets

    def _coerce(self, val: Any) -> Any:
        if isinstance(val, (int, float)):
            return val
        s = str(val).strip()
        try:
            if "." in s:
                return float(s)
            return int(s)
        except ValueError:
            return s

    def join_sheets(
        self,
        left: SheetData,
        right: SheetData,
        on_key: str,
        how: str = "inner",
    ) -> list[dict[str, Any]]:
        right_index: dict[Any, list[dict[str, Any]]] = {}
        for r in right.rows:
            k = r.get(on_key)
            if k is not None:
                right_index.setdefault(k, []).append(r)

        joined: list[dict[str, Any]] = []
        for lr in left.rows:
            k = lr.get(on_key)
            matches = right_index.get(k, [])
            if matches:
                for mr in matches:
                    merged = dict(lr)
                    for rk, rv in mr.items():
                        if rk != on_key:
                            merged[rk if rk not in merged else f"{right.name}_{rk}"] = rv
                    joined.append(merged)
            elif how == "left":
                joined.append(dict(lr))
        return joined

    def deduplicate(
        self,
        rows: list[dict[str, Any]],
        subset_cols: list[str],
        keep: str = "first",
    ) -> tuple[list[dict[str, Any]], int]:
        seen: dict[tuple[Any, ...], int] = {}
        out: list[dict[str, Any]] = []
        removed = 0
        seq = rows if keep == "first" else list(reversed(rows))
        for r in seq:
            key = tuple(r.get(c) for c in subset_cols)
            if key in seen:
                removed += 1
                continue
            seen[key] = 1
            out.append(r)
        if keep == "last":
            out.reverse()
        return out, removed

    def group_aggregate(
        self,
        rows: list[dict[str, Any]],
        group_col: str,
        value_col: str,
    ) -> dict[str, Any]:
        groups: dict[Any, dict[str, Any]] = {}
        null_or_invalid = 0
        for r in rows:
            g = r.get(group_col)
            v = r.get(value_col)
            if not isinstance(v, (int, float)):
                null_or_invalid += 1
                continue
            entry = groups.setdefault(g, {"group": g, "sum": 0.0, "count": 0, "avg": 0.0})
            entry["sum"] = round(entry["sum"] + float(v), 6)
            entry["count"] += 1
            entry["avg"] = round(entry["sum"] / entry["count"], 6)
        return {
            "rows_input": len(rows),
            "null_or_invalid_excluded": null_or_invalid,
            "groups": list(groups.values()),
        }

    def export_workbook(
        self,
        rows: list[dict[str, Any]],
        out_path: Path,
        summary_groups: Optional[list[dict[str, Any]]] = None,
        add_chart: bool = True,
    ) -> Path:
        openpyxl, BarChart, Reference = _require_openpyxl()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "ProcessedData"

        if rows:
            headers = list(rows[0].keys())
            ws.append(headers)
            for r in rows:
                ws.append([self._safe_cell(r.get(h)) for h in headers])

        if summary_groups is not None:
            ws_sum = wb.create_sheet("Summary")
            ws_sum.append(["group", "sum", "count", "avg"])
            for g in summary_groups:
                ws_sum.append([self._safe_cell(g["group"]), g["sum"], g["count"], g["avg"]])
            if add_chart and len(summary_groups) > 0:
                chart = BarChart()
                chart.title = "Grouped Totals"
                data_ref = Reference(ws_sum, min_col=2, min_row=1, max_row=len(summary_groups) + 1)
                cats_ref = Reference(ws_sum, min_col=1, min_row=2, max_row=len(summary_groups) + 1)
                chart.add_data(data_ref, titles_from_data=True)
                chart.set_categories(cats_ref)
                ws_sum.add_chart(chart, "F2")

        wb.save(str(out_path))
        wb.close()
        return out_path

    def _safe_cell(self, val: Any) -> Any:
        # Prevent spreadsheet formula injection on exported strings
        if isinstance(val, str) and val.startswith(("=", "+", "-", "@")):
            return f"'{val}"
        return val

    def join_sheets_with_stats(
        self,
        left: SheetData,
        right: SheetData,
        on_key: str,
        how: str = "inner",
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        if on_key not in left.headers or on_key not in right.headers:
            raise ValueError(f"Join key '{on_key}' missing from sheet headers.")
        right_index: dict[Any, list[dict[str, Any]]] = {}
        for r in right.rows:
            k = r.get(on_key)
            if k is not None:
                right_index.setdefault(k, []).append(r)
        joined: list[dict[str, Any]] = []
        unmatched = 0
        expansion_rows = 0
        for lr in left.rows:
            k = lr.get(on_key)
            matches = right_index.get(k, [])
            if matches:
                if len(matches) > 1:
                    expansion_rows += len(matches) - 1
                for mr in matches:
                    merged = dict(lr)
                    for rk, rv in mr.items():
                        if rk != on_key:
                            merged[rk if rk not in merged else f"{right.name}_{rk}"] = rv
                    joined.append(merged)
            else:
                unmatched += 1
                if how == "left":
                    joined.append(dict(lr))
        return joined, {
            "left_rows": len(left.rows),
            "right_rows": len(right.rows),
            "unmatched_left_rows": unmatched,
            "duplicate_key_expansion_rows": expansion_rows,
            "output_rows": len(joined),
        }

    def verify_exported_workbook(
        self,
        out_path: Path,
        expected_min_rows: int = 0,
        expected_groups: Optional[list[dict[str, Any]]] = None,
        expect_chart: bool = True,
    ) -> dict[str, Any]:
        openpyxl, _, _ = _require_openpyxl()
        wb = openpyxl.load_workbook(str(out_path), data_only=True)
        try:
            has_proc = "ProcessedData" in wb.sheetnames
            has_sum = "Summary" in wb.sheetnames
            proc_rows = max(0, wb["ProcessedData"].max_row - 1) if has_proc else 0
            charts = len(wb["Summary"]._charts) if has_sum else 0
            groups_ok = True
            if expected_groups is not None:
                if not has_sum:
                    groups_ok = False
                else:
                    ws_s = wb["Summary"]
                    actual_map: dict[Any, tuple[float, int]] = {}
                    for r in ws_s.iter_rows(min_row=2, values_only=True):
                        if r and r[0] is not None:
                            actual_map[r[0]] = (round(float(r[1]), 6), int(r[2]))
                    for eg in expected_groups:
                        key = eg["group"]
                        exp_pair = (round(float(eg["sum"]), 6), int(eg["count"]))
                        if actual_map.get(key) != exp_pair:
                            groups_ok = False
                            break
            ok = has_proc and proc_rows >= expected_min_rows and groups_ok and (not expect_chart or charts >= 1)
            return {"verified": ok, "sheets": wb.sheetnames, "data_rows": proc_rows, "charts": charts, "groups_verified": groups_ok}
        finally:
            wb.close()

    def run_pipeline(
        self,
        file_path: Path,
        left_sheet: str,
        right_sheet: str,
        on_key: str,
        out_path: Path,
        how: str = "inner",
        dedup_cols: Optional[list[str]] = None,
        keep: str = "first",
        group_col: str = "",
        value_col: str = "",
        add_chart: bool = True,
    ) -> dict[str, Any]:
        sheets = self.load_file(file_path)
        if left_sheet not in sheets:
            raise ValueError(f"Missing left_sheet '{left_sheet}'. Available: {list(sheets.keys())}")
        if right_sheet not in sheets:
            raise ValueError(f"Missing right_sheet '{right_sheet}'. Available: {list(sheets.keys())}")
        if not on_key:
            raise ValueError("on_key is required.")
        if not group_col or not value_col:
            raise ValueError("group_col and value_col are required.")
        joined, join_stats = self.join_sheets_with_stats(sheets[left_sheet], sheets[right_sheet], on_key=on_key, how=how)
        rows = joined
        removed = 0
        if dedup_cols:
            rows, removed = self.deduplicate(joined, subset_cols=dedup_cols, keep=keep)
        agg = self.group_aggregate(rows, group_col=group_col, value_col=value_col)
        self.export_workbook(rows, out_path, summary_groups=agg["groups"], add_chart=add_chart)
        ver = self.verify_exported_workbook(
            out_path, expected_min_rows=len(rows), expected_groups=agg["groups"], expect_chart=add_chart
        )
        if not ver["verified"]:
            if out_path.exists():
                out_path.unlink()
            raise ValueError(f"Exported workbook verification failed: {ver}")
        return {
            "operation": "pipeline",
            "joined_rows": len(joined),
            "join_stats": join_stats,
            "dedup_removed": removed,
            "final_rows": len(rows),
            "verification": ver,
            **agg,
        }

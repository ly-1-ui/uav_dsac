"""Combine the four published Monte Carlo table images under their original header."""

import csv

import numpy as np
from PIL import Image

from plot_four_algorithms_convergence import DEFAULT_RUNS, ROOT


def table_parts(path):
    with Image.open(path) as source:
        gray = np.asarray(source.convert("L"))
        # Long horizontal rules bound the header and the one data row.
        lines = np.flatnonzero((gray < 160).sum(axis=1) > 0.8 * source.width)
        rules = np.split(lines, np.flatnonzero(np.diff(lines) > 1) + 1)
        if len(rules) != 3 or not lines.size:
            raise ValueError(f"Expected a bordered, one-row table in {path}")
        top, middle, bottom = rules
        header = source.crop((0, int(top[0]), source.width, int(middle[-1]) + 1))
        row = source.crop((0, int(middle[-1]) + 1, source.width, int(bottom[-1]) + 1))
        return header.convert("RGB"), row.convert("RGB")


def main():
    parts = []
    columns = ("Algorithm", "Average CRB (rad^2)", "Distance (m)", "Reward",
               "Cost", "Commun. Con.", "Altitude Con.", "Arrival Rate",
               "Feasible Rate", "Energy per Meter")
    rows = []
    for run in DEFAULT_RUNS.values():
        path = run / "monte_carlo_validation/Monte_Carlo_Summary_Table.png"
        with path.with_name("monte_carlo_summary_table.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            summary, = csv.DictReader(stream)
        rows.append([summary[column] for column in columns])
        header, row = table_parts(path)
        if not parts:
            parts.append(header)
        elif not np.array_equal(np.asarray(header), np.asarray(parts[0])):
            raise ValueError(f"Different table header or column layout in {path}")
        parts.append(row)
    margin = 30
    combined = Image.new("RGB", (parts[0].width, sum(p.height for p in parts) + 2 * margin), "white")
    y = margin
    for part in parts:
        combined.paste(part, (0, y))
        y += part.height
    output = ROOT / "runs/four_algorithms_monte_carlo/Monte_Carlo_Combined_Tables.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.save(output, dpi=(300, 300))
    csv_path = output.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    print(csv_path)
    print(output)


if __name__ == "__main__":
    main()

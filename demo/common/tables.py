def single_cell(value: float | None, number_format: str = ".3g") -> str:
    """Table cell of a number formatted by number_format, n/a if missing."""
    if value is None:
        cell = "n/a"
    else:
        cell = f"{value:{number_format}}"
    return cell


def write_tables(
    header: list[str],
    tex_header: list[str],
    rows: list[list[str]],
    csv_file: str,
    tex_file: str,
):
    """Write the same table as csv (with header) and as a LaTeX tabular
    (with tex_header, written as is; underscores of the cells are escaped)."""
    assert len(tex_header) == len(header), "one LaTeX column name per column"
    with open(csv_file, "w") as f:
        f.write(",".join(header) + "\n")
        for row in rows:
            f.write(",".join(row) + "\n")
    with open(tex_file, "w") as f:
        f.write("\\begin{tabular}{" + "l" * len(header) + "}\n")
        f.write("\\hline\n")
        f.write(" & ".join(tex_header) + " \\\\\n")
        f.write("\\hline\n")
        for row in rows:
            f.write(" & ".join(row).replace("_", "\\_") + " \\\\\n")
        f.write("\\hline\n")
        f.write("\\end{tabular}\n")

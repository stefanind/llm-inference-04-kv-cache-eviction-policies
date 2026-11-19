"""Execute notebooks without modifying learners' files.

Default: run the actual notebooks; unfinished exercises skip their test/lab calls.
--reference: replace tagged exercise cells in memory with optional reference imports.
--write-student-outputs: save executed default notebooks, refusing edited exercises.
--quick: execute code in-process with Agg, useful for fast assertion checks.
Default execution uses real Jupyter kernels through nbclient and exercises rich outputs.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import nbformat
from nbclient import NotebookClient


def validate_one(path, args):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    exercise_cells = [cell for cell in notebook.cells if "exercise" in cell.metadata.get("tags", [])]
    assert len(exercise_cells) == 1, f"Expected one exercise cell: {path.name}"
    if args.write_student_outputs:
        assert not args.reference, "Reference execution must never overwrite student notebooks"
        assert "raise NotImplementedError" in exercise_cells[0].source
    if args.reference:
        names = notebook.metadata.eviction_course.reference_symbols
        exercise_cells[0].source = "from solutions.reference import " + ", ".join(names)
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{path.name}:cell{i}", "exec")
    if args.quick:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.show = lambda: plt.close("all")
        namespace = {"__name__": "__main__"}
        for cell in notebook.cells:
            if cell.cell_type == "code":
                exec(compile(cell.source, path.name, "exec"), namespace)
    else:
        client = NotebookClient(notebook, timeout=180, kernel_name="python3",
                                resources={"metadata": {"path": str(ROOT)}})
        client.execute()
        output_text = "\n".join(output.get("text", "") for cell in notebook.cells
                                if cell.cell_type == "code" for output in cell.outputs)
        if args.reference:
            assert "All exercise tests passed." in output_text
            assert "Lab completed." in output_text
            assert "Exercise not implemented yet" not in output_text
        else:
            # The committed fresh exercises intentionally skip, while teaching demos execute.
            assert any(output.output_type == "display_data" for cell in notebook.cells
                       if cell.cell_type == "code" for output in cell.outputs), "Expected plot output"
        if args.write_student_outputs:
            nbformat.write(notebook, path)
    return {"notebook": path.name, "mode": "reference" if args.reference else "student", "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--write-student-outputs", action="store_true")
    args = parser.parse_args()
    assert not (args.quick and args.write_student_outputs)
    paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(paths) == 14, f"Expected 14 notebooks, found {len(paths)}"
    started = time.monotonic()
    records = []
    for path in paths:
        record = validate_one(path, args)
        records.append(record)
        print(f"PASS {record['mode']:9} {path.name}", flush=True)
    report_dir = ROOT / "validation_artifacts"
    report_dir.mkdir(exist_ok=True)
    mode = "reference" if args.reference else "student"
    kind = "quick" if args.quick else "kernels"
    report = {"mode": mode, "execution": kind, "elapsed_seconds": round(time.monotonic()-started, 2), "results": records}
    (report_dir / f"{mode}_{kind}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(records)} notebooks ({mode}, {kind}) in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()

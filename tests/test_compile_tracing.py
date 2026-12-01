"""
Test recording what Julia compiles while our public functions run.
"""

# pylint: disable=missing-function-docstring

import json
import os
import subprocess
import sys
from textwrap import dedent

from dafpy.compile_tracing import SWITCH
from dafpy.compile_tracing import report

# A call no workload makes (a vector of ``int8``), so Julia compiles for it.
SESSION = dedent("""
    import numpy as np
    import dafpy

    dafpy.memory_daf(name="traced").add_axis("cell", ["A", "B"]).set_vector(
        "cell", "level", np.array([1, 2], dtype="int8")
    )
    dafpy.memory_daf(name="traced").add_axis("cell", ["A", "B"]).set_vector(
        "cell", "level", np.array([3, 4], dtype="int8")
    )
    """)


def test_compile_tracing(tmp_path) -> None:
    subprocess.run([sys.executable, "-c", SESSION], env=dict(os.environ, **{SWITCH: str(tmp_path)}), check=True)

    names = os.listdir(tmp_path)
    assert any(name.startswith("trace.") and name.endswith(".jl") for name in names)
    records_names = [name for name in names if name.startswith("compiles.") and name.endswith(".jsonl")]
    assert len(records_names) == 1

    with open(tmp_path / records_names[0], encoding="utf8") as file:
        entries = [json.loads(line) for line in file]
    set_vector_entries = [entry for entry in entries if entry["callable"] == "dafpy.data.DafWriter.set_vector"]
    assert len(set_vector_entries) == 1
    assert set_vector_entries[0]["arguments"]["value"] == "ndarray[int8, (2,)]"
    assert set_vector_entries[0]["call_site"].startswith("<string>:")
    assert set_vector_entries[0]["compiled"]

    text = report(str(tmp_path))
    assert "dafpy.data.DafWriter.set_vector" in text
    julia_part = text.split("for their Workloads", 1)[1]
    assert "DataAxesFormats:" in julia_part
    assert "DataAxesFormats.Writers.set_vector!" in julia_part
    assert "Array{Int8, 1}" in julia_part  # NOT F-STRING
    assert "PyArray" not in julia_part


# Calls no workload makes (vectors of ``int8``, ``int16`` and ``uint16``), each under another compile handler, then the
# report.
HANDLERS_SESSION = dedent("""
    import numpy as np
    import dafpy

    def set_level(dtype):
        dafpy.memory_daf(name="traced").add_axis("cell", ["A", "B"]).set_vector(
            "cell", "level", np.array([1, 2], dtype=dtype)
        )

    set_level("int8")
    assert dafpy.compile_handler(dafpy.AbnormalHandler.ErrorHandler) == dafpy.AbnormalHandler.WarnHandler
    try:
        set_level("int16")
        print("NOT RAISED")
    except RuntimeError as error:
        print("RAISED:", error)
    dafpy.compile_handler(dafpy.AbnormalHandler.IgnoreHandler)
    set_level("uint16")
    dafpy.compile_report()
    """)


def test_compile_handlers(tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", HANDLERS_SESSION],
        env=dict(os.environ, **{SWITCH: "1"}),
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    directory = tmp_path / "metacells_compiles"

    # By default, a warning per call which compiled (only the first of the three ``set_vector`` calls warns).
    assert result.stderr.count("dafpy.data.DafWriter.set_vector compiled Julia code for") == 1

    # The error handler raises after the call returns.
    assert "RAISED: dafpy.data.DafWriter.set_vector compiled Julia code for" in result.stdout
    assert "NOT RAISED" not in result.stdout

    # The report starts with the versions, and is saved beside the records.
    assert "Python: " in result.stdout
    assert "dafpy: " in result.stdout
    with open(directory / "report.txt", encoding="utf8") as file:
        saved = file.read()
    assert saved.startswith("Python: ")
    assert "dafpy.data.DafWriter.set_vector" in saved
    assert f"This report is saved in: {directory / 'report.txt'}" in result.stdout


def test_report_of_nothing(tmp_path) -> None:
    text = report(str(tmp_path))
    assert text.startswith("Python: ")
    assert text.endswith("Nothing compiled.")


def test_compile_report_without_tracing() -> None:
    environment = {name: value for name, value in os.environ.items() if name != SWITCH}
    result = subprocess.run(
        [sys.executable, "-c", "import dafpy\ndafpy.compile_report()"],
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Compile tracing is not enabled" in result.stdout

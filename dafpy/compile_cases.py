"""
The cases of the compile test (for internal use): calls of ``dafpy``, each on a storage variant of the data (see
``compile_data``). The workload runs every case in ``CASES``, so the code they compile is cached. The compile test runs
the same cases, and checks that none of them compiles anything. It is not part of the API, so the package does not
import it.

Each write is made on each writable storage, and each read on a memory repository and on a chain of files repositories.
To cover a new case (e.g. one a user's compile report shows), add a line to ``_WRITES`` or ``_READS``.
"""

from dataclasses import dataclass
from typing import Callable
from typing import List
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp  # type: ignore

from .copies import copy_all
from .data import DafReader
from .data import DafWriter
from .formats import memory_daf
from .views import viewer

__all__ = ["CompileCase", "CASES"]


@dataclass(frozen=True)
class CompileCase:
    """
    A case of the compile test: its ``name``, the ``storage`` variant of the data (a name in
    ``compile_data.STORAGES``), and the ``call`` to make on the opened data.
    """

    name: str
    storage: str
    call: Callable[[DafReader], object]


def _writer(daf: DafReader) -> DafWriter:
    # The ``daf`` of a writable storage, as a writer.
    assert isinstance(daf, DafWriter)
    return daf


# The writes, by name, each with the kind of value users pass.
_WRITES: List[Tuple[str, Callable[[DafReader], object]]] = [
    (
        "set_vector.float32",
        lambda daf: _writer(daf).set_vector("cell", "float32", np.array([1, 2, 3, 4], dtype="float32")),
    ),
    (
        "set_vector.uint32",
        lambda daf: _writer(daf).set_vector("cell", "uint32", np.array([1, 2, 3, 4], dtype="uint32")),
    ),
    ("set_vector.int64", lambda daf: _writer(daf).set_vector("cell", "int64", np.array([1, 2, 3, 4], dtype="int64"))),
    ("set_vector.bool", lambda daf: _writer(daf).set_vector("cell", "bool", np.array([True, False, True, False]))),
    ("set_vector.str", lambda daf: _writer(daf).set_vector("cell", "str", np.array(["a", "b", "c", "d"]))),
    (
        "set_vector.series",
        lambda daf: _writer(daf).set_vector("cell", "series", pd.Series([1.0, 2.0, 3.0, 4.0], dtype="float32")),
    ),
    ("set_vector.list", lambda daf: _writer(daf).set_vector("cell", "list", ["a", "b", "c", "d"])),
    (
        "set_matrix.float32",
        lambda daf: _writer(daf).set_matrix("gene", "cell", "float32", np.ones((6, 4), dtype="float32", order="F")),
    ),
    (
        "set_matrix.uint32",
        lambda daf: _writer(daf).set_matrix("gene", "cell", "uint32", np.ones((6, 4), dtype="uint32", order="F")),
    ),
    (
        "set_matrix.bool",
        lambda daf: _writer(daf).set_matrix("gene", "cell", "bool", np.ones((6, 4), dtype="bool", order="F")),
    ),
    (
        "set_matrix.sparse_float32",
        lambda daf: _writer(daf).set_matrix(
            "gene", "cell", "sparse_float32", sp.csc_matrix(np.eye(6, 4, dtype="float32"))
        ),
    ),
    (
        "set_matrix.sparse_bool",
        lambda daf: _writer(daf).set_matrix("gene", "cell", "sparse_bool", sp.csc_matrix(np.eye(6, 4, dtype="bool"))),
    ),
    ("set_scalar", lambda daf: _writer(daf).set_scalar("scalar", 1.0)),
]

# The reads, by name, of each stored kind of data.
_READS: List[Tuple[str, Callable[[DafReader], object]]] = [
    ("get_np_vector.uint32", lambda daf: daf.get_np_vector("cell", "n_UMIs")),
    ("get_np_vector.float32", lambda daf: daf.get_np_vector("cell", "age")),
    ("get_np_vector.str", lambda daf: daf.get_np_vector("cell", "type")),
    ("get_np_vector.bool", lambda daf: daf.get_np_vector("gene", "is_marker")),
    ("get_np_vector.sparse_bool", lambda daf: daf.get_np_vector("gene", "is_lateral")),
    ("get_pd_vector.uint32", lambda daf: daf.get_pd_vector("cell", "n_UMIs")),
    ("get_pd_vector.float32", lambda daf: daf.get_pd_vector("cell", "age")),
    ("get_pd_vector.str", lambda daf: daf.get_pd_vector("cell", "type")),
    ("get_pd_vector.bool", lambda daf: daf.get_pd_vector("gene", "is_marker")),
    ("get_pd_vector.sparse_bool", lambda daf: daf.get_pd_vector("gene", "is_lateral")),
    ("get_np_matrix.float32", lambda daf: daf.get_np_matrix("gene", "cell", "fraction")),
    ("get_np_matrix.sparse_bool", lambda daf: daf.get_np_matrix("gene", "cell", "is_high")),
    ("get_np_matrix.sparse_float64", lambda daf: daf.get_np_matrix("gene", "gene", "correlation")),
    ("get_pd_matrix.float32", lambda daf: daf.get_pd_matrix("gene", "cell", "fraction")),
    ("get_pd_matrix.sparse_bool", lambda daf: daf.get_pd_matrix("gene", "cell", "is_high")),
    ("get_pd_matrix.sparse_float64", lambda daf: daf.get_pd_matrix("gene", "gene", "correlation")),
    ("query", lambda daf: daf["@ cell : age"]),
    ("get_pd_frame", lambda daf: daf.get_pd_frame("cell")),
    ("axis_np_entries", lambda daf: daf.axis_np_entries("cell")),
    ("axis_np_vector", lambda daf: daf.axis_np_vector("cell")),
    ("has_axis", lambda daf: daf.has_axis("cell")),
    ("has_vector", lambda daf: daf.has_vector("cell", "age")),
    ("vectors_set", lambda daf: sorted(daf.vectors_set("cell"))),
    ("viewer", lambda daf: viewer(daf, name="view").description()),
    ("copy_all", lambda daf: copy_all(destination=memory_daf(name="copy"), source=daf)),
]

#: The cases the workload covers.
CASES: List[CompileCase] = [
    *[CompileCase(f"{name}.{storage}", storage, call) for storage in ("memory", "files") for name, call in _WRITES],
    *[
        CompileCase(f"{name}.{storage}", storage, call)
        for storage in ("memory", "files_chain")
        for name, call in _READS
    ],
]

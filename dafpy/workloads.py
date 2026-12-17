"""
Make the calls of a typical session (for internal use).

The Julia package ``DafPy`` runs this while it is precompiled, so the code these calls compile is cached, and a session
does not compile it again. It is not part of the API, so the package does not import it.
"""

import os
import tempfile
from typing import Dict

import numpy as np
import scipy.sparse as sp  # type: ignore

from .compile_cases import CASES
from .compile_data import STORAGES
from .copies import copy_all
from .data import DafReader
from .data import DafWriter
from .formats import complete_daf
from .formats import files_daf
from .formats import memory_daf
from .formats import open_daf
from .formats import set_base_daf_links
from .views import viewer

__all__ = ["run_workload"]


def run_workload() -> None:
    """
    Make the calls of a typical session, on small data in a temporary directory, and every compile case (see
    ``compile_cases``) (for internal use).
    """
    with tempfile.TemporaryDirectory() as directory:
        _run_compile_cases(directory)

        path = os.path.join(directory, "workload")
        files = files_daf(path, "w+", name="workload")
        assert isinstance(files, DafWriter)
        memory = memory_daf(name="workload")

        for daf in (memory, files):
            daf.add_axis("cell", ["A", "B", "C"])
            daf.add_axis("gene", np.array(["X", "Y"]))
            daf.set_vector("cell", "age", np.array([1, 2, 3], dtype="float32"))
            daf.set_vector("cell", "type", ["T", "U", "T"])
            daf.set_matrix("gene", "cell", "UMIs", np.array([[1, 2, 3], [4, 5, 6]], dtype="uint32", order="F"))
            daf.set_matrix(
                "gene", "cell", "is_high", sp.csc_matrix(np.array([[True, False, True], [False, False, True]]))
            )

        # A repository above the first, as metacells repositories are chained. Opening it follows the link to its base.
        top_path = os.path.join(directory, "top")
        top = files_daf(top_path, "w+", name="top")
        assert isinstance(top, DafWriter)
        top.add_axis("cell", ["A", "B", "C"])
        top.add_axis("gene", np.array(["X", "Y"]))
        set_base_daf_links(top, files)

        for reader in (memory, open_daf(path), complete_daf(path), complete_daf(top_path)):
            reader.get_np_vector("cell", "age")
            reader.get_pd_vector("cell", "type")
            reader.get_np_matrix("gene", "cell", "UMIs")
            reader.get_pd_matrix("gene", "cell", "is_high")
            _ = reader["@ cell : age"]
            _ = reader.get_pd_query("@ cell : age")
            _ = reader.get_pd_query("@ cell [ age > 1 ] @ gene :: UMIs")
            viewer(reader, name="view").description()
            copy_all(destination=memory_daf(name="copy"), source=reader)


def _run_compile_cases(directory: str) -> None:
    # Every compile case, each on its storage variant of the data, in a directory of its own.
    daf_of_storage: Dict[str, DafReader] = {}
    for case in CASES:
        daf = daf_of_storage.get(case.storage)
        if daf is None:
            storage_directory = os.path.join(directory, case.storage)
            os.makedirs(storage_directory)
            daf = STORAGES[case.storage](storage_directory)()
            daf_of_storage[case.storage] = daf
        case.call(daf)

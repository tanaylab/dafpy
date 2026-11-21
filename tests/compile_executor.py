"""
Run the compile test's cases (the package's ``CASES``, then the ``CANARY``) in a fresh process, with compile tracing
enabled (``METACELLS_TRACE_COMPILE``). Run it as ``python -m tests.compile_executor <directory>``. Each case makes its
call on its storage variant of the data. Each call which compiles raises (``ErrorHandler``). It is printed as
``RAISED <case> <step>: <message>``, where the step is ``open`` or ``call``. The data of each storage variant is made
in the ``directory``. At the end, this prints the compile report.
"""

import os
import sys
from typing import Dict

import dafpy as dp
from dafpy.compile_cases import CASES
from dafpy.compile_data import STORAGES

from .compile_cases import CANARY


def main(directory: str) -> None:
    """
    Run all the cases, then the canary, then print the compile report.
    """
    daf_of_storage: Dict[str, dp.DafReader] = {}
    for case in [*CASES, CANARY]:
        print(f"CASE {case.name}", flush=True)
        daf = daf_of_storage.get(case.storage)
        if daf is None:
            # Writing the data isn't what a user does here, so what it compiles is ignored. Opening it is.
            storage_directory = os.path.join(directory, case.storage)
            os.makedirs(storage_directory)
            dp.compile_handler(dp.AbnormalHandler.IgnoreHandler)
            open_daf = STORAGES[case.storage](storage_directory)
            dp.compile_handler(dp.AbnormalHandler.ErrorHandler)
            try:
                daf = open_daf()
            except RuntimeError as error:
                # The error came after opening it, so open it again (now compiled) to run the cases on it.
                print(f"RAISED {case.name} open: {error}", flush=True)
                daf = open_daf()
            daf_of_storage[case.storage] = daf
        try:
            case.call(daf)
        except RuntimeError as error:
            print(f"RAISED {case.name} call: {error}", flush=True)
    dp.compile_report()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m tests.compile_executor <directory>")
    main(sys.argv[1])

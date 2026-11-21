"""
The compile test's own cases, beside the package's ``CASES`` (see ``dafpy.compile_cases``). The ``CANARY`` is the one
case the workload must never cover, so it always compiles, which shows the test detects compiling at all.
"""

from typing import Set

from dafpy.compile_cases import CompileCase

__all__ = ["CANARY", "KNOWN_GAPS"]

#: The case the workload must never cover: cell counts stored as ``Int8``, which no repository has.
CANARY = CompileCase("canary", "int8_counts", lambda daf: daf.get_np_vector("cell", "n_UMIs"))

#: The cases which still compile, until the workload covers them; it shrinks to empty. A compile shows under the first
#: case which needs it, so covering one may move a gap to a later case. The test fails if a case here stops compiling,
#: so it must then be removed.
KNOWN_GAPS: Set[str] = {
    "get_np_vector.sparse_bool.memory",
    "get_np_vector.uint32.files_chain",
    "get_np_vector.uint32.memory",
    "get_pd_frame.files_chain",
    "get_pd_frame.memory",
    "query.memory",
    "viewer.files_chain",
    "viewer.memory",
}

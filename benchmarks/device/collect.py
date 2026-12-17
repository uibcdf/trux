"""Make owned mesh arrays from a reusable transfer slot in one host pass."""

import ctypes as ct
import hashlib
import operator

import numpy as np


class Collector:
    """Keep the optional host operation separate from CUDA and strict recovery."""

    def __init__(self, library):
        path = library.resolve(strict=True)
        fn = ct.CDLL(str(path)).trx_collect
        fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t]
        fn.restype = ct.c_int
        self._copy = fn
        self.digest = hashlib.sha256(path.read_bytes()).hexdigest()

    def __call__(self, cells, sites):
        n = operator.index(sites)
        if (
            n < 4
            or n > np.iinfo(np.int32).max
            or not isinstance(cells, np.ndarray)
            or cells.dtype != np.int32
            or cells.ndim != 2
            or cells.shape[1] != 4
            or not len(cells)
            or not cells.flags.c_contiguous
            or not cells.flags.aligned
        ):
            raise ValueError("expected aligned, contiguous int32 tetrahedra")
        owned = np.empty(cells.shape, dtype=np.int32)
        seen = np.zeros(n, dtype=bool)
        if not self._copy(
            cells.ctypes.data, cells.size, owned.ctypes.data, seen.ctypes.data, n
        ):
            raise ValueError("invalid vertex index")
        return owned, np.flatnonzero(~seen).astype("i4")

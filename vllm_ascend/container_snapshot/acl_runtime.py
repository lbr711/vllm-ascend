# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bind the ACL snapshot process APIs in the current worker."""

import os
import platform
from ctypes import CDLL, c_int, c_void_p

from vllm.logger import logger

_ACL_RT_LIB: CDLL | None = None


def _get_acl_rt_lib() -> CDLL:
    global _ACL_RT_LIB
    if _ACL_RT_LIB is not None:
        return _ACL_RT_LIB
    try:
        _ACL_RT_LIB = CDLL("libacl_rt.so")
    except OSError:
        ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/cann")
        arch = "aarch64" if platform.machine() == "aarch64" else "x86_64"
        lib_path = os.path.join(ascend_home, f"{arch}-linux", "lib64", "libacl_rt.so")
        _ACL_RT_LIB = CDLL(lib_path)
    return _ACL_RT_LIB


def call_aclrt_snapshot_api(worker, api_name: str) -> None:
    api = getattr(_get_acl_rt_lib(), api_name)
    api.argtypes = [c_int, c_void_p]
    api.restype = c_int
    result = api(os.getpid(), None)
    if result != 0:
        logger.error(
            "[snapshot][worker] runtime API failed: rank=%s api=%s status=%s",
            worker.rank,
            api_name,
            result,
        )
        raise RuntimeError(f"Snapshot runtime API failed: api={api_name} status={result}")

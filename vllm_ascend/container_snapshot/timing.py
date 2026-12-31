# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Log the duration of each successful worker snapshot operation."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

from vllm.logger import logger


@contextmanager
def timed_worker_operation(worker, operation: str) -> Iterator[None]:
    start = time.perf_counter()
    logger.info("[snapshot][worker] %s started: rank=%s", operation, worker.rank)
    yield
    logger.info(
        "[snapshot][worker] %s completed: rank=%s duration=%.2f s",
        operation,
        worker.rank,
        time.perf_counter() - start,
    )

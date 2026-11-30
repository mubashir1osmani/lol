"""Shared persistent asyncio event loop for synchronous worker threads.

LiteLLM's async client (``acompletion`` / ``Router.acompletion``) starts a
process-global background ``LoggingWorker._worker_loop()`` task bound to
whichever event loop is running. Calling ``asyncio.run()`` per request creates
and tears down short-lived event loops from worker threads, causing concurrent
loop switches and ``Task was destroyed but it is pending!`` errors at loop
shutdown.

Running async LiteLLM / OpenAI Agents SDK coroutines on one shared, long-lived
event loop keeps ``LoggingWorker`` bound to a single live loop for the lifetime
of the process, preserves the caller's ``contextvars.Context`` (including
OpenTelemetry active spans), and cleanly flushes and stops ``LoggingWorker``
before closing the loop on process exit.
"""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import contextvars
import logging
import sys
import threading
from collections.abc import Coroutine
from typing import Any, TypeVar

T = TypeVar("T")

_guard = threading.Lock()
_loop: asyncio.AbstractEventLoop | None = None
_thread: threading.Thread | None = None
_atexit_registered = False


def _ensure_loop() -> asyncio.AbstractEventLoop:
    """Start the shared background event loop thread on first use."""
    global _loop, _thread, _atexit_registered
    with _guard:
        if _loop is not None and _loop.is_running() and _thread is not None and _thread.is_alive():
            return _loop

        ready = threading.Event()
        holder: list[asyncio.AbstractEventLoop] = []

        def _loop_main() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            holder.append(loop)
            ready.set()
            try:
                loop.run_forever()
            finally:
                try:
                    pending = asyncio.all_tasks(loop)
                    for task in pending:
                        task.cancel()
                    if pending:
                        loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                    loop.run_until_complete(loop.shutdown_asyncgens())
                except Exception:
                    logging.debug("Shared async loop cleanup encountered an error", exc_info=True)
                finally:
                    loop.close()

        thread = threading.Thread(target=_loop_main, name="litellm-async-loop", daemon=True)
        thread.start()
        ready.wait(timeout=5.0)
        if not holder:
            raise RuntimeError("Shared async event loop failed to start")
        _loop = holder[0]
        _thread = thread
        if not _atexit_registered:
            atexit.register(shutdown_shared_loop)
            _atexit_registered = True
        return _loop


def get_shared_loop() -> asyncio.AbstractEventLoop:
    """Return the shared persistent asyncio event loop, starting it if needed."""
    return _ensure_loop()


def run_coro_sync(coro: Coroutine[Any, Any, T], *, timeout: float | None = None) -> T:
    """Run ``coro`` on the shared persistent loop, preserving caller contextvars and OTel context."""
    from aria.core.tracing import capture_otel_context, ensure_otel_context

    loop = _ensure_loop()
    caller_ctx = contextvars.copy_context()
    otel_ctx = capture_otel_context()
    result_future: concurrent.futures.Future[T] = concurrent.futures.Future()
    task_holder: list[asyncio.Task[T] | None] = [None]

    def _schedule() -> None:
        if result_future.cancelled():
            coro.close()
            return

        async def _run_in_context() -> T:
            with ensure_otel_context(otel_ctx, force=True):
                return await coro

        wrapped = _run_in_context()
        try:
            task: asyncio.Task[T] = caller_ctx.run(loop.create_task, wrapped)
        except Exception as exc:
            wrapped.close()
            coro.close()
            if not result_future.done():
                result_future.set_exception(exc)
            return
        task_holder[0] = task

        def _on_done(done_task: asyncio.Task[T]) -> None:
            if result_future.done():
                return
            if done_task.cancelled():
                result_future.cancel()
                return
            exc = done_task.exception()
            if exc is not None:
                result_future.set_exception(exc)
            else:
                result_future.set_result(done_task.result())

        task.add_done_callback(_on_done)

    loop.call_soon_threadsafe(_schedule)
    try:
        return result_future.result(timeout=timeout)
    except concurrent.futures.TimeoutError as exc:
        task = task_holder[0]
        if task is not None:
            loop.call_soon_threadsafe(task.cancel)
        raise TimeoutError() from exc


async def _drain_litellm_logging_worker(timeout: float) -> None:
    """Flush and stop LiteLLM's global LoggingWorker if already imported."""
    mod = sys.modules.get("litellm.litellm_core_utils.logging_worker")
    if mod is None:
        return
    worker = getattr(mod, "GLOBAL_LOGGING_WORKER", None)
    if worker is None:
        return
    bound_loop = getattr(worker, "_bound_loop", None)
    current_loop = asyncio.get_running_loop()
    if bound_loop is not None and bound_loop is not current_loop:
        return
    flush_fn = getattr(worker, "flush", None)
    if callable(flush_fn):
        try:
            await asyncio.wait_for(flush_fn(), timeout=max(0.2, timeout * 0.5))
        except Exception:
            logging.debug("LiteLLM LoggingWorker flush during shutdown did not complete cleanly", exc_info=True)
    stop_fn = getattr(worker, "stop", None)
    if callable(stop_fn):
        try:
            await stop_fn(timeout=max(0.2, timeout * 0.5))
        except Exception:
            logging.debug("LiteLLM LoggingWorker stop during shutdown did not complete cleanly", exc_info=True)


def shutdown_shared_loop(timeout: float = 3.0) -> None:
    """Gracefully drain LiteLLM's LoggingWorker and stop the shared loop."""
    global _loop, _thread
    with _guard:
        loop = _loop
        thread = _thread
        _loop = None
        _thread = None
    if loop is None:
        return
    if loop.is_running():
        fut = asyncio.run_coroutine_threadsafe(_drain_litellm_logging_worker(timeout), loop)
        try:
            fut.result(timeout=max(0.5, timeout))
        except Exception:
            logging.debug("Shared async loop drain timed out", exc_info=True)
        loop.call_soon_threadsafe(loop.stop)
    if thread is not None and thread.is_alive() and thread is not threading.current_thread():
        thread.join(timeout=max(1.0, timeout))

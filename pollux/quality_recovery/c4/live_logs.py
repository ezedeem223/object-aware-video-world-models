"""Bounded use of Kaggle's installed official version-specific log streamer.

The daemon owns the official generator. The supervised short-lived worker
exits after the read window, closing its process and sockets. A read timeout,
empty log or disconnected stream is never a terminal GPU-job conclusion.
"""
import json
import queue
import re
import threading
import time


def clean(value, secrets=()):
    text = str(value)
    for secret in secrets:
        if secret:
            text = text.replace(secret, '[REDACTED]')
    text = re.sub(r'https?://[^\s\"\']+', '[REMOTE_URL_REDACTED]', text)
    return re.sub(r'(?i)Bearer\s+\S+', 'Bearer [REDACTED]', text)


def native_progress(text):
    rows = []
    for line in text.splitlines():
        begin = line.find('{')
        if begin < 0:
            continue
        try:
            value = json.loads(line[begin:])
        except ValueError:
            continue
        if isinstance(value, dict) and value.get('event') in ('C4_PROGRESS', 'role_start', 'role_complete', 'role_alive'):
            rows.append(value)
    return rows


def capture(api, reference, version, *, window_seconds=12, maximum_bytes=2097152, secrets=()):
    if type(version) is not int or version < 2:
        raise PermissionError('One explicit actual owner-run version, never a publisher save')
    events = queue.Queue(maxsize=256)
    stop = threading.Event()
    began = time.monotonic()

    def reader():
        iterator = None
        try:
            iterator = api.kernels_logs_stream(reference + '/' + str(version))
            for event in iterator:
                while not stop.is_set():
                    try:
                        events.put(('event', event), timeout=.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    break
            if not stop.is_set():
                events.put(('end', None), timeout=.2)
        except BaseException as exc:
            if not stop.is_set():
                try:
                    events.put(('error', dict(type=type(exc).__name__, detail=clean(exc, secrets))), timeout=.2)
                except queue.Full:
                    pass
        finally:
            if iterator is not None:
                try:
                    iterator.close()
                except (AttributeError, ValueError):
                    pass

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    pieces, size, count, ended, error, truncated = [], 0, 0, False, None, False
    try:
        while time.monotonic()-began < window_seconds:
            try:
                kind, value = events.get(timeout=min(.2, max(.001, window_seconds-(time.monotonic()-began))))
            except queue.Empty:
                continue
            if kind == 'end':
                ended = True
                break
            if kind == 'error':
                error = value
                break
            data = value.get('data', '') if isinstance(value, dict) else str(value)
            data = clean(data, secrets)
            encoded = data.encode('utf-8')
            if size+len(encoded) > maximum_bytes:
                truncated = True
                break
            pieces.append(data)
            size += len(encoded)
            count += 1
    finally:
        stop.set()
    text = ''.join(pieces)
    progress = native_progress(text)
    return dict(text=text, events=count, bytes=size, end_of_log_observed=ended,
                read_window_expired=not ended and error is None and not truncated,
                truncated=truncated, error=error, capture_seconds=time.monotonic()-began,
                latest_native_progress=progress[-1] if progress else None,
                native_progress_records=len(progress), stream_silence_is_not_GPU_termination=True,
                new_GPU_starts=0, new_model_calls=0)

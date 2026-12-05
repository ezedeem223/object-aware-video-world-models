"""Bounded saved-log telemetry; never evaluates a tensor or advances training."""
import json
from pathlib import Path


def complete_rows(path, maximum=32768):
    """Ignore a partial append; a process heartbeat is not committed progress."""
    path = Path(path)
    if not path.is_file():
        return []
    size = path.stat().st_size
    if not size:
        return []
    with path.open('rb') as stream:
        stream.seek(max(0, size - maximum))
        data = stream.read(maximum)
    lines = data.split(b'\n')[:-1]
    result = []
    for line in lines:
        try:
            value = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if isinstance(value, dict):
            result.append(value)
    return result


class Progress:
    def __init__(self, root, role, ranks, began, interval=15, stalled_seconds=180):
        self.root, self.role, self.ranks = Path(root), role, tuple(ranks)
        self.began = self.last_advance = self.last_emit = began
        self.interval, self.stalled_seconds = interval, stalled_seconds
        self.is_fit = role in ('fit_head', 'fit_tail')
        self.start = 4096 if role == 'fit_tail' else 0
        self.stop = 8192 if role == 'fit_tail' else 4096
        self.minimum = self.start
        self.per_rank = {rank: dict(rank=rank, committed_global_update=self.start if self.is_fit else None,
                                   loss=None, forward_calls=None, decoded_frames=None) for rank in self.ranks}

    def snapshot(self, now, phase_elapsed):
        for rank in self.ranks:
            folder = self.root / 'workers' / f'{self.role}_rank{rank}'
            state = self.per_rank[rank]
            if self.is_fit:
                rows = complete_rows(folder / 'TRAINING_CURVE.log')
                if rows:
                    row = rows[-1]
                    update, cursor = row.get('logical_global_update'), row.get('global_cursor')
                    if (type(update) is not int or type(cursor) is not int or cursor != update * 4 or
                            not self.start <= update <= self.stop or update < state['committed_global_update']):
                        raise ValueError('Saved committed-update/cursor progress must remain monotonic and registered')
                    state.update(committed_global_update=update, loss=row.get('loss'))
            else:
                for row in complete_rows(folder / 'COUNTERS.log'):
                    if row.get('operation') == 'C3_forward_successes':
                        state['forward_calls'] = row['cumulative']
                    elif row.get('operation') == 'R4_decoder_successes':
                        state['decoded_frames'] = row['cumulative']
            state['worker_terminal_present'] = (folder / 'WORKER_RESULT.json').is_file()
        if self.is_fit:
            minimum = min(x['committed_global_update'] for x in self.per_rank.values())
            if minimum > self.minimum:
                self.minimum, self.last_advance = minimum, now
        self.last_emit = now
        elapsed = now - self.began
        return dict(event='C3_PROGRESS', role=self.role, elapsed_phase_seconds=round(phase_elapsed, 2),
                    elapsed_role_seconds=round(elapsed, 2), rank_progress=list(self.per_rank.values()),
                    committed_global_update_both_ranks=self.minimum if self.is_fit else None,
                    target_global_update=self.stop if self.is_fit else None,
                    next_schedule_cursor=self.minimum * 4 if self.is_fit else None,
                    seconds_without_committed_advance=round(now-self.last_advance, 2) if self.is_fit else None,
                    committed_updates_per_second=(self.minimum-self.start)/elapsed if self.is_fit and elapsed > 0 else None,
                    live_process_is_not_progress=True, progress_from='complete saved native rows; no extra model call')

    def due(self, now):
        return now - self.last_emit >= self.interval

    def stopped_progress(self, now):
        if self.is_fit and self.minimum < self.stop and now-self.last_advance >= self.stalled_seconds:
            return 'No committed update on both ranks for180seconds; bounded technical stop, no retry'
        return None

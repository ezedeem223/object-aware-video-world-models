"""C4 saved-row telemetry, with no tensor inspection or extra model calls."""
from ..c3.progress import Progress as NativeProgress, complete_rows


class Progress(NativeProgress):
    def snapshot(self, now, phase_elapsed):
        value = super().snapshot(now, phase_elapsed)
        value['event'] = 'C4_PROGRESS'
        for rank in self.ranks:
            state = self.per_rank[rank]
            state.pop('decoded_frames', None)
            if self.is_fit:
                continue
            folder = self.root/'workers'/f'{self.role}_rank{rank}'
            for row in complete_rows(folder/'COUNTERS.log'):
                names = dict(C4_forward_successes='native_forward_calls',
                    paired_transformer_forwards='paired_forward_calls',
                    R4_decoder_successes='decoder_calls',
                    R4_decoded_frame_occurrences='decoded_frame_occurrences')
                field = names.get(row.get('operation'))
                if field:
                    state[field] = row['cumulative']
        value['rank_progress'] = list(self.per_rank.values())
        value['progress_from'] = 'complete saved C4 commits and actual counters; no extra neural call'
        return value

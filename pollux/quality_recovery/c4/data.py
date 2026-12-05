"""Consume the actual sealed C4 source admission; never repeat or repair it.

Construction/use belongs to the separately granted numerical route. The
completed source-only grant does not authorize loading this neural loader.
No array or tensor is opened merely by importing these definitions.
"""
from pathlib import Path


class Bridge:
    def __init__(self, resources, meter):
        import numpy as np
        from ..c3.data import Bridge as NativeBridge
        from ..c3.contract import absolute, fp, read
        self.resources, self.meter = resources, meter
        self.native = NativeBridge(resources, meter)
        self.data, self.tokens = self.native.data, self.native.tokens
        self.rows, self.schedule = self.native.rows, self.native.schedule
        self.registry, self.units = self.native.registry, self.native.units
        self.schedule_record = self.native.schedule_record
        root = absolute(resources['C4_source_admission_path'])
        terminal = read(root/'TERMINAL.json')
        verified = read(root/'C4_SOURCE_INDEPENDENT_SAVED_VERIFICATION.json')
        if (terminal['status'] != 'C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED'
                or terminal['verified'] is not True
                or verified['status'] != 'C4_SOURCE_ADMISSION_VERIFIED_RETAINED_NOT_GRANTED'
                or fp(root/'FINAL_SEAL.json') != terminal['seal']):
            raise PermissionError('Actual successful sealed source admission required, never a prepared proposal')
        if fp(root/'C4_SOURCE_ADMISSION_RESULT.json') != verified['result_identity']:
            raise PermissionError('Exact measured C4 source result')
        self.support = read(root/'C4_SOURCE_ADMISSION_RESULT.json')
        if self.support['required_support_failures'] or self.support['unique_source_pairs'] != 39:
            raise PermissionError('Every proposed term and every original source pair qualified before fit')
        self.paired_schedule = read(root/'C4_AUXILIARY_PAIRED_SCHEDULE.json')
        if fp(root/'C4_AUXILIARY_PAIRED_SCHEDULE.json') != verified['paired_schedule_identity']:
            raise PermissionError('The actual once-materialized auxiliary schedule, no regeneration')
        if fp(root/'C4_PAIRED_SOURCE_SUPPORT.json') != verified['paired_source_support_identity']:
            raise PermissionError('Exact new per-event eligibility and actual owner proof')
        self.pairs = {p['pair_id']: p for p in read(root/'C4_PAIRED_SOURCE_SUPPORT.json')['pairs']}
        names = dict(previous='C4_PREVIOUS_OWNER.npy', pixels='C4_TRANSITION_OBJECT_MASKS_PACKED.npy',
            cells='C4_TRANSITION_OBJECT_CELLS.npy', eligible='C4_TRANSITION_OBJECT_ELIGIBLE.npy',
            known='C4_TRANSITION_OBJECT_KNOWN.npy')
        self.tables = {}
        for key, name in names.items():
            meter.reserve('C4_support_array_maps')
            self.tables[key] = np.load(root/name, mmap_mode='r', allow_pickle=False)
        shapes = dict(previous=(22343,), pixels=(22343, 3, 512), cells=(22343, 3, 64),
            eligible=(22343, 3), known=(22343, 3))
        for key, shape in shapes.items():
            if self.tables[key].shape != shape:
                raise ValueError('No altered source-support axes: '+key)
        if len(self.paired_schedule['events']) != 512 or self.paired_schedule['arm_generated_frames'] != 16804:
            raise ValueError('Actual fixed 512-event / 16804-frame source schedule')

    def window(self, row_index, *, tensor=True):
        import numpy as np
        raw = self.native.window(row_index, tensor=False)
        targets = raw['owner_indices'][1:]
        if not np.array_equal(self.tables['previous'][targets], raw['owner_indices'][:-1]):
            raise ValueError('Derived source masks use this exact original previous/current clock')
        valid = raw['valid'].astype(bool)
        cells = np.array(self.tables['cells'][targets]) & valid[:, None, None]
        eligible = np.array(self.tables['eligible'][targets]) & valid[:, None]
        self.meter.reserve('ordinary_object_support_windows')
        if not tensor:
            return dict(raw, object_cells=cells, object_eligible=eligible)
        import torch
        from ..d2c2.training import tensor_window
        result = tensor_window(raw, torch.as_tensor(raw['tokens'], dtype=torch.int64, device='cpu'))
        result['object_cells'] = torch.as_tensor(cells, dtype=torch.bool, device='cpu')
        result['object_eligible'] = torch.as_tensor(eligible, dtype=torch.bool, device='cpu')
        return result

    def pair(self, global_update, rank, *, device):
        import numpy as np
        import torch
        from .source_contracts import paired_object_regions
        if (type(global_update) is not int or not 1 <= global_update <= 8192
                or global_update % 16 or rank not in (0, 1)):
            raise ValueError('Only the precommitted global paired-update cadence')
        event = self.paired_schedule['events'][global_update//16-1]
        if event['global_update'] != global_update:
            raise ValueError('Exact paired schedule cursor')
        owned = event['rank_pairs'][rank]
        row = self.pairs[owned['pair_id']]
        h = row['h']
        if owned['rank'] != rank or owned['horizon'] != h or row['kind'] != event['kind']:
            raise ValueError('One whole same-class pair co-located on each rank')
        owners = np.asarray(row['arm_owner_indices'], np.int64)
        targets, previous = owners[:, 5:], owners[:, 4:-1]
        if targets.shape != (2, h) or not np.array_equal(self.tables['previous'][targets], previous):
            raise ValueError('No future owner substitution or shifted event clock')
        pixels = np.unpackbits(np.asarray(self.tables['pixels'][targets]), axis=-1,
            bitorder='big').reshape(2, h, 3, 64, 64).astype(bool)
        known = np.asarray(self.tables['known'][targets])
        paired = np.stack([paired_object_regions(pixels[:, j], known[:, j])['pixels'] for j in range(h)])
        ranking = np.zeros((h, 3, 64), bool)
        for j, step in enumerate(row['steps']):
            if (step['h'] != j+1 or step['target_owners'] != targets[:, j].tolist()
                    or step['source_object_transition_known'] != known[:, j].tolist()):
                raise ValueError('Immutable per-step object knowledge and pairID support')
            for obj in range(3):
                ranking[j, obj, step['pairID_cells'][obj]] = True
        rgb = np.asarray(self.data.rgb[targets])
        self.meter.reserve('paired_target_frame_reads', 2*h)
        self.meter.reserve('paired_source_pairs')
        roi = np.zeros((64, 64), bool)
        roi.flat[row['anchor_source_ball_ROI_indices']] = True
        def tensor(value, dtype):
            # Control defaults remain CPU. Transfer is explicit at the final
            # consumer; no implicit default-device NumPy sharing is used.
            return torch.as_tensor(value, dtype=dtype, device='cpu').to(device)
        source = dict(target_ids=tensor(np.asarray(self.tokens[targets], np.int64), torch.int64),
            rgb=tensor(rgb, torch.float32)/255., valid_cells=tensor(np.ones((2, h, 64), bool), torch.bool),
            valid_pixels=tensor(np.ones((2, h, 64, 64), bool), torch.bool),
            object_pixels=tensor(pixels, torch.bool), paired_object_pixels=tensor(paired, torch.bool),
            pairID_cells=tensor(ranking, torch.bool), anchor_ball_pixels=tensor(roi, torch.bool),
            event_h=h, source_kind=row['kind'], pair_id=row['pair_id'])
        return dict(observed_ids=tensor(np.asarray(self.tokens[owners[:, :5]], np.int64), torch.int64),
            historical_actions=tensor(np.asarray([row['past4_native_actions']]*2, np.int64), torch.int64),
            action_driver=tensor(np.asarray(row['future_native_actions'], np.int64), torch.int64),
            source=source, pair_id=row['pair_id'], pair_event=global_update//16-1,
            h=h, kind=row['kind'])

    def observed(self, arm):
        return self.native.observed(arm)

    def action_driver(self, arm):
        return self.native.action_driver(arm)

    def source_owners(self, arm):
        return self.native.source_owners(arm)

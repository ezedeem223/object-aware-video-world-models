"""Admit the exact saved R4 cache; never build or repair a token cache.

Data/window access belongs to TRAIN, teacher and scorer roles. The generator
receives only the separately returned five-grid prefix and one action at a time.
"""
from collections import Counter, defaultdict
from pathlib import Path
from . import CACHE_SHA, R4_STATE_SHA
from .contract import absolute, read, write, fp


def draw_component(schedule_record,draw):
    batch=schedule_record['batches'][draw//4]
    labels=batch['component']
    if len(labels)!=4 or len(batch['rows'])!=4:raise ValueError('Native full four-window batch')
    value=labels[draw%4]
    if value not in ('base','positive','null'):raise ValueError('Native per-draw component')
    return value


class Bridge:
    def __init__(self, resources, meter):
        import numpy as np
        from ..d2c2.source import Data
        self.resources, self.meter = resources, meter
        meter.reserve('source_array_maps', 4)
        self.data = Data(absolute(resources['source_dir']))
        self.manifest = read(absolute(resources['cache_manifest_path']))
        self.tokens = np.load(absolute(resources['cache_path']), mmap_mode='r', allow_pickle=False)
        self.rows = read(absolute(resources['index_path']))['rows']
        self.schedule_record = read(absolute(resources['schedule_path']))
        self.schedule = self.schedule_record['schedule']
        self.registry = read(absolute(resources['registry_path']))
        self.units = read(absolute(resources['event_units_path']))['units']
        m = self.manifest
        if (m['status'] != 'FROZEN_R4_ADOPT_GO_CACHE' or m['codec_state_sha'] != R4_STATE_SHA or
                m['identity']['sha256'] != CACHE_SHA or self.tokens.shape != (22343, 64) or
                self.tokens.dtype != np.uint16 or self.data.count != 22343 or
                len(self.schedule) != 32768 or len(self.rows) != 19246 or
                len(self.registry['evaluation_arms']) != 55 or len(self.units) != 39):
            raise ValueError('Exact qualified R4 cache, ownership and fixed C3 schedule')
        if fp(self.data.path/'FIT_OWNERS.json') != m['ownership_identity']:
            raise ValueError('Cache owner order, not ordinal or pixel-hash guessing')

    def window(self, row_index, *, tensor=True):
        import numpy as np
        self.meter.reserve('training_window_reads')
        row = self.rows[int(row_index)]
        raw = self.data.window(row, include_rgb=False)
        ids = np.asarray(self.tokens[raw['owner_indices']], dtype=np.int64)
        if ids.shape != (21, 64) or ids.min() < 0 or ids.max() > 511:
            raise ValueError('Aligned21 observation grids, native20 target transitions')
        if not tensor:
            return dict(raw, tokens=ids)
        from ..d2c2.training import tensor_window
        import torch
        return tensor_window(raw, torch.as_tensor(ids, dtype=torch.int64))

    def observed(self, arm):
        """This API returns no future RGB, target IDs, masks, reward or end."""
        import numpy as np
        rid, parent = arm['root_id'], arm['parent']
        p = self.data.parents[rid, parent]
        owners = [self.data.keymap[rid, 'NATURAL', None, None, p['elapsed']+h]
            for h in range(-4, 1)]
        actions = list(p['past4_actions'])
        if len(owners) != 5 or len(actions) != 4:
            raise ValueError('Exact native historical prefix')
        return dict(ids=np.asarray(self.tokens[owners], dtype=np.int64),
            historical_actions=actions, observed_owner_indices=owners,
            observed_frame_keys=[self.data.records[i]['key'] for i in owners])

    def action_driver(self, arm):
        """The driver owns this tape; Session.step never accepts the tape."""
        stream = self.data.streams['|'.join(map(str,
            (arm['root_id'], 'BRANCH', arm['parent'], arm['arm'])))]
        actions = list(stream['labels']['actions'])
        if len(actions) != 32 or any(type(x) is not int or not 0 <= x < 6 for x in actions):
            raise ValueError('Registered32 source-native action IDs')
        return actions

    def source_owners(self, arm):
        return [self.data.keymap[arm['root_id'], 'BRANCH', arm['parent'], arm['arm'], h]
            for h in range(1, 33)]


def admit(resources, meter, output):
    """One authorized saved-source bridge pass; no model or re-encoding."""
    import numpy as np
    bridge = Bridge(resources, meter)
    data = bridge.data
    demo_prefix=bridge.observed(bridge.registry['evaluation_arms'][0])
    if len({i//4 for i in demo_prefix['observed_owner_indices']})>2:
        raise ValueError('Fixed five-observation live prefix exceeds two native-cache-shaped encoder calls')
    for start in range(0, 22343, 256):
        stop = min(start+256, 22343)
        ids = bridge.tokens[start:stop]
        meter.reserve('cache_owner_checks', stop-start)
        if ids.min() < 0 or ids.max() > 511:
            raise ValueError('All22343 cache rows within0..511')
        packed = np.asarray(data.packed[start:stop])
        masks = np.unpackbits(packed, axis=-1, bitorder='big').reshape(-1,64,64)
        cells = masks.reshape(-1,8,8,8,8).any(axis=(2,4)).reshape(-1,64)
        for offset, mask in enumerate(cells):
            owner = data.records[start+offset]
            expected = np.zeros(64, bool)
            expected[owner['ball_cells']] = True
            if owner['index'] != start+offset or not np.array_equal(expected, mask):
                raise ValueError('Exact recorded single-dilated target-neighborhood binary tiles')
        meter.check()
    # The complete overlap check uses the sealed R4 integer arrays already
    # measured in R02; it is not another encoder call or a whole R3 cache.
    for overlap in resources['cache_overlap_paths']:
        meter.reserve('saved_overlap_archive_reads')
        with np.load(absolute(overlap), allow_pickle=False) as saved:
            keys = set(saved.files)
            owner_key = 'owner_indices' if 'owner_indices' in keys else 'indices'
            token_key = 'tokens' if 'tokens' in keys else 'ids'
            owners = saved[owner_key].astype(np.int64)
            expected = saved[token_key].reshape(-1,64).astype(np.int64)
            if not np.array_equal(bridge.tokens[owners].astype(np.int64), expected):
                raise ValueError('Exact saved R4 terminal/FIT cache overlap')
    exposures = defaultdict(Counter)
    unique = defaultdict(set)
    mark_hist = defaultdict(Counter)
    event_membership=defaultdict(list)
    for number,unit in enumerate(bridge.units):
        for row_index in unit['rows']:event_membership[int(row_index)].append((number,unit))
    event_exposures=defaultdict(Counter)
    composition=Counter();sampled_owners=set();sampled_roots=set();sampled_families=set()
    root_families={}
    for owner in bridge.data.records:
        rid,family=owner['root_id'],owner['family_id']
        if rid in root_families and root_families[rid]!=family:raise ValueError('One original family per source root')
        root_families[rid]=family
    computed = {}
    if (bridge.schedule_record['counts']!=dict(base=29492,positive=1638,null=1638) or
            len(bridge.schedule_record['batches'])!=8192 or
            [i for batch in bridge.schedule_record['batches'] for i in batch['rows']]!=bridge.schedule):
        raise ValueError('Exact original90/5/5 ordered batch schedule; no regeneration')
    for draw, row_index in enumerate(bridge.schedule):
        component = draw_component(bridge.schedule_record,draw)
        if row_index not in computed:
            w = bridge.window(row_index, tensor=False)
            sampled_owners.update(map(int,w['owner_indices']))
            valid = w['valid'].astype(bool)
            k = w['cell_mask'].sum(-1)
            statuses = [data.records[int(i)]['status'] for i in w['owner_indices'][1:]]
            changed=w['tokens'][1:]!=w['tokens'][:-1]
            changed_count=changed.sum(-1)
            changed_marked=(changed&w['cell_mask']).sum(-1)
            computed[row_index] = (valid, k, statuses,changed_count,changed_marked)
        valid, k, statuses,changed_count,changed_marked = computed[row_index]
        meta=bridge.rows[row_index]
        # Root/family ownership comes from the original metadata,never RGB
        # deduplication or a model prediction.
        root_id=meta['root_id']
        root_family=root_families.get(root_id)
        if root_family is None:raise ValueError('Actual source family ownership')
        composition[(component,root_family,root_id,meta['stream'],str(meta.get('parent')))]+=1
        sampled_roots.add(root_id);sampled_families.add(root_family)
        unique[component].add(int(row_index))
        for scope, begin in [('native20',0),('forecast16',4)]:
            key = component+' / '+scope
            exposures[key]['window_occurrences'] += 1
            for t in range(begin,20):
                if not valid[t]:
                    exposures[key]['invalid_transitions'] += 1
                    continue
                marked = int(k[t])
                exposures[key]['valid_transitions'] += 1
                exposures[key]['valid_tokens'] += 64
                exposures[key]['marked_cells'] += marked
                exposures[key]['unmarked_cells'] += 64-marked
                exposures[key]['normalized_weight_mass'] += 64
                exposures[key]['marked_weight_mass'] += 128*marked/(64+marked)
                exposures[key]['source_changed_tokens'] += int(changed_count[t])
                exposures[key]['marked_source_changed_tokens'] += int(changed_marked[t])
                exposures[key]['source_changed_weight_mass'] += 64*(int(changed_count[t])+int(changed_marked[t]))/(64+marked)
                exposures[key]['status_'+statuses[t]] += 1
                mark_hist[key][marked] += 1
        for number,unit in event_membership[int(row_index)]:
            t=unit['transition'];kind=unit['kind']
            key=component+' / overlapping_'+kind+'_event_membership'
            event_exposures[key]['event_occurrences']+=1
            if valid[t]:
                marked=int(k[t])
                event_exposures[key]['valid_forecast_events']+=1
                event_exposures[key]['marked_cells_at_event']+=marked
                event_exposures[key]['marked_weight_mass_at_event']+=128*marked/(64+marked)
                event_exposures[key]['source_changed_cells_at_event']+=int(changed_count[t])
        if draw % 128 == 0:
            meter.check()
    result = dict(status='EXACT_R4_SOURCE_CACHE_BRIDGE_ADMITTED',
        resource_identity=resources['self_identity'],
        owners=22343, cache_identity=fp(absolute(resources['cache_path'])),
        cache_manifest_identity=fp(absolute(resources['cache_manifest_path'])),
        source_owner_identity=fp(data.path/'FIT_OWNERS.json'), ordered_schedule_identity=fp(absolute(resources['schedule_path'])),
        mask='Original single-dilated target-owned visible neighborhood; binary any tile intersection',
        windows=19246, schedule_draws=32768, exposures={k:dict(v) for k,v in exposures.items()},
        unique_window_counts={k:len(v) for k,v in unique.items()},
        marked_cell_histograms={k:dict(v) for k,v in mark_hist.items()},
        event_exposures_with_overlapping_membership={k:dict(v) for k,v in event_exposures.items()},
        overlapping_counts_are_not_additive_or_independent=True,
        actual_composition=[dict(component=k[0],family_id=k[1],root_id=k[2],stream=k[3],parent=k[4],draws=v)
            for k,v in sorted(composition.items())],
        actual_sampled_roots=len(sampled_roots),actual_sampled_families=len(sampled_families),
        actual_unique_sampled_frame_owners=len(sampled_owners),
        weight_mass_precision='Source-mask formula in float64;actualFP32-rounded production mass is recorded in native curves',
        action_clock=dict(historical_observations=5,historical_actions=4,
            forecast_action='a_(h+3)',forecast_target='z_(h+4)',h_is_one_based=True),
        new_source_encodes=0, cache_regenerations=0, DEV_FINAL_access=False,
        scientific_scope='TRAIN_FEASIBILITY_ONLY')
    write(Path(output)/'SOURCE_CACHE_BRIDGE.json', result)
    return result


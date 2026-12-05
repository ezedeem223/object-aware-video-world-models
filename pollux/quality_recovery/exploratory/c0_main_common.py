"""One retained C0 trajectory; same finite controls, separately granted scope."""
from pathlib import Path
from types import FunctionType

from . import c0_common as base
from .c0_contracts import require,digest

ROOT=base.ROOT
PREP=ROOT/'configs/quality_recovery/c0_20261127_main_pregrant'
STUDY=ROOT/'.cache/quality_recovery/r1s_closed56_exploratory_video_learning_20261125_r1/c0_20261127_main01'
PILOT=base.STUDY
read=base.read;output=base.output;fp=base.fp
load_members=base.load_members;save_arrays=base.save_arrays;read_input=base.read_input


def clone(fn,**values):
    return FunctionType(fn.__code__,{**fn.__globals__,**values},fn.__name__,fn.__defaults__,fn.__closure__)


class Meter(base.Meter):
    check=clone(base.Meter.check,STUDY=STUDY)


io_guard=clone(base.io_guard,ROOT=ROOT,STUDY=STUDY)


def grant():
    path=PREP/'owner_decisions/EX_C_E.json'
    require(path.is_file(),'C0_EX_C_E_NOT_GRANTED: disposable EX-B2 is not retained-training authority')
    g=read(path);p=read(PREP/'PROTOCOL.json');b=read(PREP/'FROZEN_BINDING.json')
    require(g.get('raw_reply') and g.get('explicit_scope_accepted') is True,'Actual retained C0 resource decision')
    require(g.get('scope')==p['scope']=='EX-C-E-ONE-RETAINED-C0-TRAIN-ONLY','One exact retained scope')
    require(g.get('binding_sha')==b['binding_sha']==digest(b['payload']),'Frozen C0 executable')
    require(g.get('protocol_sha')==b['payload']['protocol_sha']==fp(PREP/'PROTOCOL.json')['sha256'],'Frozen C0 protocol')
    for name in ('hard_cumulative_seconds','worker_memory_bytes','supervisor_memory_bytes','output_bytes','device','threads','caps',
                 'target_updates','checkpoint_update','planned_restore_count'):
        require(g.get(name)==p[name],'Exact retained resource '+name)
    require(g.get('C1_updates')==g.get('GPU_jobs')==g.get('reserved_DEV_reads')==g.get('FINAL_reads')==g.get('retries')==0,'No other retained experiment/data/device authority')
    require(g.get('C0_trajectories')==1 and g.get('C0_native_objective_unchanged') is True,'One native C0 baseline')
    require(g.get('cohort')==p['cohort']=='TRAIN_FEASIBILITY_ONLY','No exposed/independent DEV switch')
    choice=g.get('C1_scientific_choice')
    require(choice in ('RETAIN_CONDITIONAL','SKIP'),'Owner C1 retain/SKIP before C0')
    if choice=='RETAIN_CONDITIONAL':
        require(g.get('C1_narrow_event_hypothesis_accepted') is True and g.get('C1_same_original_D1_exception_accepted') is True,'Explicit narrow C1 scientific acceptance, not execution')
    for name,want in b['payload']['files'].items():require(fp(ROOT/name)==want,'Retained executable/metadata drift '+name)
    require(fp(PILOT/'FINAL_SEAL.json')==p['EX_B2_seal'],'Closed EX-B2 evidence')
    p['protocol_sha']=b['payload']['protocol_sha'];p['C1_scientific_choice']=choice
    return p


def setup(stage):
    import tempfile
    directory=STUDY/(stage+'_tmp');directory.mkdir();tempfile.tempdir=str(directory)


def load_tokens(p,meter):
    from .c0_data import Data
    spec=p['token_input'];a=load_members(ROOT/spec['path'],spec['identity'],p['token_cache_members'],meter,'tokens')
    data=Data(a,p);data.validate();return data


def load_reference(p,meter):
    receipt=read(STUDY/'REFERENCE_RECEIPT.json')
    return load_members(STUDY/'REFERENCE_DATA.npz',receipt['identity'],p['reference_cache_members'],meter,'reference')


def read_checkpoint(path,identity,meter):
    import torch
    meter.reserve('checkpoint_hash_passes');require(fp(path)==identity,'Exact checkpoint before load')
    meter.reserve('checkpoint_loads');state=torch.load(path,map_location='cpu',weights_only=True)
    meter.reserve('checkpoint_hash_passes');require(fp(path)==identity,'Checkpoint immutable during load')
    return state


def build_model(p,saved):
    import torch
    from pollux.phase3 import Phase3Model,codec_hash
    from pollux.checkpoint import assert_equal,cpu_tree
    from .c0_profile import parameter_count
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(p['seed']);model=Phase3Model(p['model'])
    model.load_state_dict(saved['model'],strict=True);assert_equal(cpu_tree(model.state_dict()),saved['model'])
    require(codec_hash(model)==p['D1_codec_sha'] and parameter_count(p['model'])==sum(x.numel() for x in model.transformer.parameters()),'Same original frozen codec and fixed architecture')
    model.assert_frozen_mode();return model


def configure_torch():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    require(not torch.cuda.is_available() and not torch.cuda.is_initialized(),'CPU1 FP32 only')


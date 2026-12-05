"""Pinned production runtime and frozen R4 loading after exact C3 authority."""
from pathlib import Path
from . import R4_STATE_SHA, R4_WEIGHTS_SHA
from .contract import absolute, fp, write, ModelMeter


def configure(resources, rank, cpu, output):
    import os
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]='1'
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    os.environ['NCCL_SOCKET_IFNAME']='=lo'
    os.environ['NCCL_IB_DISABLE']='1'
    temp=Path(output)/'tmp';temp.mkdir()
    os.environ['TMPDIR']=str(temp)
    for key,name in [('TORCHINDUCTOR_CACHE_DIR','inductor'),('TRITON_CACHE_DIR','triton'),
            ('CUDA_CACHE_PATH','cuda'),('XDG_CACHE_HOME','xdg')]:os.environ[key]=str(temp/name)
    import tempfile
    tempfile.tempdir=str(temp)
    import random
    import numpy as np
    import torch
    if os.name != 'posix' or not torch.cuda.is_available() or torch.cuda.device_count()!=2:
        raise RuntimeError('Exact owner-manual two-T4 CUDA worker')
    os.sched_setaffinity(0,{cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float32)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.set_float32_matmul_precision('highest')
    expected=resources['runtime']
    if torch.__version__!=expected['torch'] or torch.version.cuda!=expected['CUDA']:
        raise RuntimeError('Pinned actual production runtime; no package upgrades')
    device=torch.device('cuda',rank)
    props=torch.cuda.get_device_properties(device)
    if props.name!='Tesla T4':raise RuntimeError('Exact profiled T4 device')
    torch.cuda.set_per_process_memory_fraction(min(1.,resources['VRAM_reserved_bytes_per_device']/props.total_memory),device)
    seed=resources['seed']
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    write(Path(output)/'RUNTIME_DEVICE_RECEIPT.json',dict(torch=torch.__version__,CUDA=torch.version.cuda,
        device=props.name,rank=rank,cpu=cpu,threads=1,precision='FP32',AMP=False,TF32=False,
        SDPA='MATH',training_dropout=.1,eval_dropout=0.,control_default='CPU',explicit_CUDA_placement=True,
        deterministic_algorithms=True,CUBLAS_WORKSPACE_CONFIG=':4096:8',NCCL_SOCKET_IFNAME='=lo',NCCL_IB_DISABLE='1'))
    return device


def load_codec(resources,meter,device):
    import torch
    from ..d2c2.codec import D2
    from ..d2c2.training import state_digest
    from ..r02.model import frozen_snapshot
    path=absolute(resources['codec_weights_path'])
    if fp(path)['sha256']!=R4_WEIGHTS_SHA:raise ValueError('Exact actual R4 weights-only file')
    meter.reserve('R4_model_initializations')
    with torch.device(device):
        codec=D2(ModelMeter(meter))
    meter.reserve('R4_weights_only_loads')
    state=torch.load(path,map_location='cpu',weights_only=True)
    codec.load_state_dict(state,strict=True);del state
    codec=codec.to(device).eval().requires_grad_(False)
    if state_digest(codec)!=R4_STATE_SHA:raise ValueError('Full qualified R4 tensor-state identity')
    if frozen_snapshot(codec)!=resources['frozen_encoder_FSQ']:
        raise ValueError('Exact R4 encoder and FSQ buffer identities')
    if sum(p.numel() for p in codec.parameters())!=1293254:
        raise ValueError('Full original codec capacity')
    meter.reserve('R4_weights_only_load_successes')
    original_encode,original_decode=codec.encode,codec.decode
    def encode(*args,**kwargs):
        value=original_encode(*args,**kwargs);meter.reserve('R4_encoder_successes');return value
    def decode(*args,**kwargs):
        value=original_decode(*args,**kwargs);meter.reserve('R4_decoder_successes');return value
    codec.encode,codec.decode=encode,decode
    return codec

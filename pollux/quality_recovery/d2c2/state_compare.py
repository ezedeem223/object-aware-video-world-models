"""Exact state comparison with explicit placement checks and useful paths.

Device mismatches fail with evidence before torch.equal is called. No value,
dtype, shape or placement tolerance is silently relaxed for optimizer state.
"""
import numpy as np
import torch


def compare_exact(left,right):
    mismatches=[];leaves=0
    def fail(path,reason,**detail):
        if len(mismatches)<32:mismatches.append(dict(path='/'.join(map(str,path)),reason=reason,**detail))
    def walk(a,b,path):
        nonlocal leaves
        if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
            leaves+=1
            if not isinstance(a,torch.Tensor) or not isinstance(b,torch.Tensor):return fail(path,'tensor_type')
            if a.dtype!=b.dtype or a.shape!=b.shape:return fail(path,'dtype_or_shape',left_dtype=str(a.dtype),right_dtype=str(b.dtype),left_shape=list(a.shape),right_shape=list(b.shape))
            if a.device!=b.device:return fail(path,'device',left_device=str(a.device),right_device=str(b.device))
            if a.device.type=='meta':return fail(path,'values_not_present_on_meta_device')
            if not torch.equal(a.detach().cpu(),b.detach().cpu()):fail(path,'exact_value')
            return
        if isinstance(a,dict) or isinstance(b,dict):
            if not isinstance(a,dict) or not isinstance(b,dict) or a.keys()!=b.keys():return fail(path,'dictionary_keys')
            for key in a:walk(a[key],b[key],(*path,key))
            return
        if isinstance(a,(list,tuple)) or isinstance(b,(list,tuple)):
            if type(a)!=type(b) or len(a)!=len(b):return fail(path,'sequence_schema')
            for index,(x,y) in enumerate(zip(a,b)):walk(x,y,(*path,index))
            return
        if isinstance(a,np.ndarray) or isinstance(b,np.ndarray):
            if not isinstance(a,np.ndarray) or not isinstance(b,np.ndarray) or a.dtype!=b.dtype or a.shape!=b.shape or not np.array_equal(a,b):fail(path,'numpy_exact_value_or_schema')
            return
        if type(a)!=type(b) or a!=b:fail(path,'scalar_exact_value',left_type=type(a).__name__,right_type=type(b).__name__)
    walk(left,right,())
    return dict(equal=not mismatches,tensor_leaves=leaves,mismatches=mismatches,
                policy='exact dtype, shape, placement and values; no tolerance; CPU copies only after placement equality')


def forensic_saved_checkpoint(path):
    """CPU-only inspection and negative controls; never runs a model or update."""
    import copy
    locations={}
    def remember(storage,location):
        locations[storage.data_ptr()]=location
        return storage
    value=torch.load(path,map_location=remember,weights_only=False)
    steps=[]
    for group in value['optimizer']['param_groups']:
        for param in group['params']:
            state=value['optimizer']['state'][param];step=state['step']
            steps.append(dict(param_id=param,checkpoint_storage_device=locations[step.untyped_storage().data_ptr()],
                              mapped_device=str(step.device),dtype=str(step.dtype),shape=list(step.shape),value=float(step),
                              capturable=group.get('capturable',False),fused=group.get('fused')))
    same=compare_exact(value,copy.deepcopy(value))
    assert same['equal']
    first=next(iter(value['optimizer']['state']));bad=copy.deepcopy(value['optimizer']);bad['state'][first]['step']+=1
    step_bad=compare_exact(value['optimizer'],bad);assert not step_bad['equal']
    bad=copy.deepcopy(value['optimizer']);bad['state'][first]['exp_avg'].reshape(-1)[0]+=1
    moment_bad=compare_exact(value['optimizer'],bad);assert not moment_bad['equal']
    dtype_bad=compare_exact(torch.tensor([6.],dtype=torch.float32),torch.tensor([6.],dtype=torch.float64));assert not dtype_bad['equal']
    placement_bad=compare_exact(torch.tensor([6.]),torch.empty(1,device='meta'));assert not placement_bad['equal']
    return dict(checkpoint_schema=value['schema'],component=value['kind'],cursor=value['cursor'],step_tensors=steps,
                CUDA_tagged_step_tensors=sum(row['checkpoint_storage_device'].startswith('cuda') for row in steps),
                CPU_mapped_step_tensors=sum(row['mapped_device']=='cpu' for row in steps),
                saved_values_deepcopy_exact=same,changed_step_rejected=step_bad,changed_moment_rejected=moment_bad,
                changed_dtype_rejected=dtype_bad,different_device_reported_without_equal_crash=placement_bad,
                model_forwards=0,optimizer_operations=0,CUDA_execution=False,
                GPU_next_step_parity='NOT_MEASURED_BY_THIS_CPU_SAVED_ONLY_INSPECTION')


def native_optimizer_policy_probe():
    """Reproduce default-device contamination without GPU or optimizer.step."""
    import inspect
    parameter=torch.nn.Parameter(torch.tensor([1.],device='cpu'))
    parameter.grad=torch.ones_like(parameter);before=parameter.detach().clone()
    def initialize():
        optimizer=torch.optim.AdamW([parameter],foreach=False,capturable=False,fused=False)
        args={name:[] for name in inspect.signature(optimizer._init_group).parameters if name!='group'}
        optimizer._init_group(optimizer.param_groups[0],**args)
        return optimizer.state[parameter]['step']
    with torch.device('meta'):contaminated=initialize()
    with torch.device('cpu'):correct=initialize()
    assert contaminated.device.type=='meta' and correct.device.type=='cpu'
    assert float(correct)==0 and torch.equal(before,parameter.detach())
    compared=compare_exact(contaminated,correct);assert not compared['equal']
    parameter.grad=None
    return dict(framework=torch.__version__,global_non_CPU_factory_step_device=str(contaminated.device),
        CPU_control_factory_step_device=str(correct.device),step_value=0.,parameters_unchanged=True,
        optimizer_state_initializations=2,optimizer_step_calls=0,model_forwards=0,CUDA_execution=False,
        comparison_rejects_placement_mismatch_without_crash=compared,
        scope='Native AdamW lazy-state initialization only; meta is a device-placement proxy, not CUDA numerical validation')

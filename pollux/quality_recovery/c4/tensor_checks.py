"""Eight explicitly priced CPU leaf VJPs, no model/codec weight loading.

Not run during preparation. Fresh complete C4 main authority is mandatory.
These algebra tests do not establish GPU parity or learned model quality.
"""
from ..c3.contract import write


def run(meter,output):
    import torch
    from torch.nn import functional as F
    from .differentiable import hard_embedding,hard_quantized
    from .objectives import _global_pair,_pixel_values
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_device('cpu')
    torch.set_default_dtype(torch.float32)
    records=[]
    def vjp(loss,inputs,name,**kwargs):
        meter.reserve('CPU_leaf_VJP_calls')
        gradients=torch.autograd.grad(loss,inputs,allow_unused=True,**kwargs)
        if any(x is not None and not bool(torch.isfinite(x).all()) for x in gradients):
            raise ValueError('Finite CPU leaf derivative: '+name)
        records.append(dict(name=name,finite=True))
        return gradients
    logits=torch.zeros((1,64,512),dtype=torch.float32,requires_grad=True)
    weights=(torch.arange(512*128,dtype=torch.float32).reshape(512,128)/65536).requires_grad_()
    ids,embedding,p=hard_embedding(logits,weights)
    if not torch.equal(ids,torch.zeros_like(ids)) or not torch.equal(embedding,weights[ids]):
        raise ValueError('Tie rule and exactly hard selected embedding value')
    gl,gw=vjp(embedding.sum(),(logits,weights),'selected-row embedding plus detached dense surrogate')
    expected=torch.zeros_like(weights);expected[0]=64
    if not torch.equal(gw,expected) or not bool(gl.abs().sum()>0):
        raise ValueError('Only selected embedding row receives weight gradient; logits get STE credit')
    logits=torch.zeros((1,64,512),requires_grad=True)
    p=logits.softmax(-1);ids=logits.argmax(-1)
    digits=(torch.arange(512)[:,None]//torch.tensor([1,8,64]))%8
    table=(digits.float()-4)/4
    q=hard_quantized(ids,p,table)
    expected=table[ids].transpose(1,2).reshape(1,3,8,8)
    if not torch.equal(q,expected):raise ValueError('Exactly hard FSQ lattice with zero surrogate correction')
    g,=vjp(q.sum(),(logits,),'fixed all512 decoder surrogate')
    if not bool(g.abs().sum()>0):raise ValueError('Fixed decoder surrogate connected')
    for correct in (False,True):
        # Per-arm derivative is -0.5/+0.5 for active correct/swapped IDs.
        values=torch.tensor([[[0.,0.],[0.,0.]],[[0.,2.],[2.,0.]],[[2.,0.],[0.,0.]]]
            if not correct else [[[2.,0.],[0.,2.]]],requires_grad=True)
        loss=(.5*(F.relu(1-(values[:,0,0]-values[:,0,1]))+
            F.relu(1-(values[:,1,1]-values[:,1,0])))).sum()
        grad,=vjp(loss,(values,),'pairID active signs' if not correct else 'pairID satisfied hinge zero')
        wanted=torch.zeros_like(values) if correct else torch.tensor([
            [[-.5,.5],[.5,-.5]],[[-.5,.5],[.5,-.5]],[[0.,0.],[.5,-.5]]])
        if not torch.equal(grad,wanted):raise ValueError('Exact one-nat independent per-arm hinge derivatives')
    for name,truth_delta,generated_values,positive in (
            ('wrong signed temporal change',1.,[0.,-1.],True),
            ('spurious motion against verified zero source',0.,[0.,1.],True),
            ('constant frame error cancels temporal but not absolute',1.,[2.,3.],False)):
        frames=torch.tensor(generated_values,requires_grad=True)
        error=((frames[1]-frames[0])-truth_delta).abs()
        grad,=vjp(error,(frames,),name)
        if positive:
            if float(error)<=0 or not torch.equal(grad[0],-grad[1]) or float(grad.abs().sum())==0:
                raise ValueError('Opposite direct frame cotangents for active signed residual')
        elif float(error)!=0 or float(grad.abs().sum())!=0 or float(frames[0].abs())==0:
            raise ValueError('Temporal cancellation never proves zero absolute frame error')
    x=torch.tensor([1.,2.],requires_grad=True)
    frame_logits=torch.zeros(4,requires_grad=True)
    targets=torch.zeros((4,21,64),dtype=torch.int64)
    valid=torch.zeros((4,20),dtype=torch.bool);valid[:,0]=True
    cells=torch.zeros((4,20,3,64),dtype=torch.bool)
    cells[:3,0,0,0]=True;cells[3,0,1,1]=True
    eligible=cells.any(-1)
    native_logits=frame_logits[:,None,None,None]*F.one_hot(torch.tensor(0),512).float()[None,None,None]
    native_logits=native_logits.expand(4,20,64,512)
    batch=dict(tokens=targets,valid=valid,reward_labels=torch.zeros((4,20),dtype=torch.int64),
        terminated=torch.zeros((4,20),dtype=torch.int64),cell_mask=torch.zeros((4,20,64),dtype=torch.bool))
    from .objectives import base_objective
    base=0.
    for micro in range(4):
        part={k:v[micro:micro+1] for k,v in batch.items()}
        outputs=(native_logits[micro:micro+1],torch.zeros((1,20,3)),torch.zeros((1,20,2)))
        meter.reserve('CPU_synthetic_base_objective_evaluations')
        base=base+base_objective(outputs,part,cells[micro:micro+1],eligible[micro:micro+1],
            native_frames=4,object_frames=(3,1,0))['loss']/2
    loss=base+(_global_pair(x[0],True,1,2)+_global_pair(x[1],False,1,2))/2
    gradient,object_gradient=vjp(loss,(x,frame_logits),'unequal global object and pair support; empty local/global object')
    expected=(-511/512)*torch.tensor([5/12,5/12,5/12,.75])
    if not torch.equal(gradient,torch.tensor([1.,0.])) or not torch.allclose(object_gradient,expected,atol=1e-6,rtol=1e-6):
        raise ValueError('World compensation once, no auxiliary microstep divisor')
    # Empty H1 temporal support has a lawful empty graph, not NaN.
    empty=torch.empty((2,0,3,64,64),requires_grad=True)
    values,eligible=_pixel_values(empty.abs(),torch.empty((2,0,64,64),dtype=torch.bool))
    if values.numel() or eligible.numel():raise ValueError('No fictitious H1 temporal transition')
    if meter.counts['CPU_leaf_VJP_calls']!=8:raise ValueError('No hidden CPU numerical derivative')
    result=dict(status='C4_CPU_LEAF_ALGEBRA_PASS',CPU_leaf_VJP_calls=8,
        synthetic_base_objective_evaluations=4,
        new_model_calls=0,weights_loaded=0,optimizer_operations=0,GPU_calls=0,
        no_claim_of_actual_neural_or_distributed_equivalence=True,records=records)
    write(output/'RESULT.json',result)
    return result

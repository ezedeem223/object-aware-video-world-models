"""Lawful synthetic engineering smoke: no data, checkpoint, ROM or neural call."""
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from pollux.quality_recovery.exploratory.c0_contracts import ExactSampler,native_valid,reprime_history
from pollux.quality_recovery.exploratory.c0_main_metrics import paired,hierarchy


def main():
    import numpy as np
    rows=[dict(sampling_probability_rational='0'),dict(sampling_probability_rational='1/3'),dict(sampling_probability_rational='2/3')]
    sampler=ExactSampler(rows,71);first=sampler.draw(40);assert 0 not in first
    state=sampler.state();following=sampler.draw(20);sampler.restore(state);assert sampler.draw(20)==following
    term=[False]*20;term[3]=True;assert native_valid(term,[False]*20)==[True]*4+[False]*16
    grids,actions=reprime_history([-4,-3,-2,-1,0],list(range(1,17)),list(range(-4,16)))
    assert grids==list(range(1,17)) and actions==list(range(1,16))
    x=np.zeros((3,64,64),np.float32);y=x.copy();y[:,7,11]=.2
    mask=np.zeros((64,64),bool);mask[7,11]=True
    correct=paired(x,y,x,y,mask);collapsed=paired(x,y,x,x,mask)
    assert correct['matched_MAE']==correct['signed_effect_residual']==0 and correct['assignment_gain']>.19
    assert collapsed['assignment_gain']==collapsed['signed_effect_improvement']==0
    nested=[dict(family_id='A',root_id='R1',parent=0,pair=str(i),score=1.) for i in range(9)]
    nested.append(dict(family_id='B',root_id='R2',parent=0,pair='one',score=0.))
    assert hierarchy(nested,'score')['value']==.5
    print('PASS: synthetic exact sampling, native validity, generated-only history, paired RGB and family reduction.')
    print('Engineering fixtures only: zero private scientific inputs, neural forwards, optimizer calls, ROM, GPU or network.')


if __name__=='__main__':main()

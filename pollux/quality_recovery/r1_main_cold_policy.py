"""Independent raw-RGB replay of the prospective selector/policy.

No producer selector, feature, acquisition or label module is imported. This
is software reimplementation with shared frozen specification, not new physics.
"""
from __future__ import annotations
import hashlib
import json

def observed_past(data,last,root):
    import numpy as np
    if last<4:return None
    result=[]
    for i in range(last-4,last+1):
        image=data['native_rgb'][i]
        def box(color,ball=False):
            yy,xx=np.nonzero(np.all(image[34:194]==color,axis=2))
            if not len(xx):return None
            l,r=int(xx.min()),int(xx.max())+1;t,b=int(yy.min())+34,int(yy.max())+35
            if ball:
                if (r-l,b-t,len(xx))!=(2,4,8):return None
            elif l!=140 or r-l!=4 or b-t not in (15,16) or len(xx)!=(r-l)*(b-t):return None
            return [l,t,r,b]
        ball=box((236,236,236),True);player=box((92,186,92))
        hud=[int.from_bytes(hashlib.sha256(np.ascontiguousarray(image[:30,a:b]).tobytes()).digest()[:8],'little') for a,b in ((100,145),(20,70))]
        result.append({'step':int(data['clock'][i]),'ball':ball,'player':player,'score':hud,
            'phase':'IN_PLAY' if ball is not None else 'UNKNOWN','domain':'FULL_NATIVE_STRICT' if ball is not None and player is not None else 'CLIPPED_OCCLUDED_OR_MORPHOLOGY_UNKNOWN',
            'pixel_sha':hashlib.sha256(image.tobytes()).hexdigest(),'reward':float(data['rewards'][i]),
            'terminal':bool(data['terminated'][i]),'truncated':bool(data['truncated'][i])})
    if any(v['reward'] or v['terminal'] or v['truncated'] for v in result) or len({tuple(v['score']) for v in result})!=1:return None
    if [v['step'] for v in result]!=list(range(last-3,last+2)):raise ValueError('Cold source cursor')
    return {'root':root,'role':'TRAIN','observations':result,'actions':[int(a) for a in data['actions'][last-3:last+1]]}

def choose(past,wanted):
    if past is None:return False,None,None
    sha=hashlib.sha256(json.dumps(past,sort_keys=True).encode()).hexdigest()
    q=past['observations'][-3:]
    if any(o['ball'] is None or o['player'] is None or o['domain']!='FULL_NATIVE_STRICT' for o in q):return False,None,sha
    balls=[o['ball'] for o in q];player=q[-1]['player'];a=balls[1][0]-balls[0][0];b=balls[2][0]-balls[1][0]
    if wanted=='BALL_NEGATIVE_OPPORTUNITY':return max(a,b)<0 and 40<=balls[-1][0]<=104,4,sha
    if min(a,b)<=0 or abs(a-b)>1:return False,None,sha
    tau=(140-balls[-1][2])/((a+b)/2)
    if tau<2 or tau>16:return False,None,sha
    vy=(balls[-1][1]-balls[0][1])/2;y=balls[-1][1]+vy*tau
    if min(balls[-1][1],y)<38 or max(balls[-1][3],y+4)>190:return False,None,sha
    top,height=player[1],player[3]-player[1];lo=max(34,top-min(24*tau,160));hi=min(178,top+min(24*tau,160))
    cone=(y+8>lo and y-4<hi+height) and (lo+height+4<y-4 or hi-4>y+8) and hi-lo>=16
    stable=len({tuple(o['player']) for o in q})==1
    selected=None
    for duration in (1,2,4,8):
        positions=[max(34,top-20*min(duration,tau)),min(178,top+20*min(duration,tau))]
        if stable:positions.append(top)
        cover=any(y+4>v and y<v+height for v in positions)
        miss=any(y+4<=v-4 or y>=v+height+4 for v in positions)
        if selected is None and cover and miss:selected=duration
    return bool(cone and selected is not None),selected,sha

def policy(past,kind,draw):
    if kind=='CORRELATED_UNIFORM' or past is None:return (0,2,3)[min(2,int(draw*3))],1/3
    last=past['observations'][-1]
    if last['ball'] is None or last['player'] is None:return (0,2,3)[min(2,int(draw*3))],1/3
    preferred=2 if last['ball'][1]+last['ball'][3]<last['player'][1]+last['player'][3] else 3
    if kind=='MISS_MIX':preferred=3 if preferred==2 else 2
    if draw<.6:return preferred,.6
    if draw<.8:return 0,.2
    return 3 if preferred==2 else 2,.2

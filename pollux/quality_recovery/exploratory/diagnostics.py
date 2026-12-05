"""TRAIN-only paired representation measurements. Imports NumPy lazily."""
from __future__ import annotations
from collections import defaultdict
import math


def ball_roi(native_a, native_b):
    import numpy as np
    mask=np.zeros((64,64),dtype=bool)
    for image in (native_a,native_b):
        same=np.all(image==np.array([236,236,236],dtype=np.uint8),axis=2)
        same[:34]=False;same[194:]=False;same[:,:20]=False;same[:,140:]=False
        yy,xx=np.nonzero(same)
        if not len(xx):return None
        x0=max(0,math.floor(xx.min()*64/160)-1);x1=min(64,math.ceil((xx.max()+1)*64/160)+1)
        y0=max(0,math.floor(yy.min()*64/210)-1);y1=min(64,math.ceil((yy.max()+1)*64/210)+1)
        mask[y0:y1,x0:x1]=True
    return mask


def paired_measurement(real_a,real_b,decoded_a,decoded_b,codes_a,codes_b,mask):
    import numpy as np
    if mask is None or not mask.any():return {'status':'UNKNOWN_NO_TWO_NATIVE_BALL_REFERENCES'}
    a=real_a.astype(np.float32)/255;b=real_b.astype(np.float32)/255
    da=decoded_a.astype(np.float32);db=decoded_b.astype(np.float32)
    if not all(np.isfinite(x).all() for x in (a,b,da,db)):
        raise ValueError('Non-finite paired image')
    mae=lambda x,y:float(np.abs(x-y)[:,mask].mean())
    matched=(mae(da,a)+mae(db,b))/2
    wrong=(mae(da,b)+mae(db,a))/2
    source=mae(a,b);decoded=mae(da,db)
    return {'status':'MEASURED', 'source64_ball_contrast':source,'decoded_ball_contrast':decoded,
        'retention_ratio':None if source==0 else decoded/source,
        'matched_ball_MAE':matched,'wrong_arm_ball_MAE':wrong,'matched_minus_wrong_gain':wrong-matched,
        'token_hamming':int(np.count_nonzero(codes_a!=codes_b)), 'roi_pixels':int(mask.sum())}


def threshold_from_calibration(rows,calibration_families):
    import numpy as np
    negative=[x['decoded_ball_contrast'] for x in rows if x['status']=='MEASURED' and
              x['family_id'] in calibration_families and x['source_label']=='NO_BALL_EFFECT' and
              x['source64_ball_contrast']==0]
    return max(1/255,float(np.quantile(negative,.95,method='linear'))) if negative else None


def decision(rows,calibration_families,threshold):
    """Family macro summaries; no independent-frame significance claim."""
    if threshold is None:
        return {'status':'EXPLORATORY_CODEC_CALIBRATION_UNDERPOWERED','C0_allowed':False}
    per=defaultdict(lambda:{'positive':[],'negative':[]})
    for r in rows:
        if r['family_id'] in calibration_families or r['status']!='MEASURED':continue
        if r['source_label']=='E1_PRE_SCORE' and r.get('anchor') and r.get('tail_equal') and r['source64_ball_contrast']>0:
            good=(r['token_hamming']>0 and r['retention_ratio']>=.25 and r['matched_minus_wrong_gain']>=1/255)
            per[r['family_id']]['positive'].append(bool(good))
        elif r['source_label']=='NO_BALL_EFFECT' and r['source64_ball_contrast']==0:
            per[r['family_id']]['negative'].append(r['decoded_ball_contrast']>threshold)
    pos=[sum(v['positive'])/len(v['positive']) for v in per.values() if v['positive']]
    neg=[sum(v['negative'])/len(v['negative']) for v in per.values() if v['negative']]
    enough=len(pos)>=4 and len(neg)>=4
    passed=enough and sum(pos)/len(pos)>=.75 and sum(neg)/len(neg)<=.10
    return {'status':'EXPLORATORY_D1_TRAIN_DIAGNOSTIC_PASS' if passed else
            'EXPLORATORY_D1_DIAGNOSTIC_NO_GO' if enough else 'EXPLORATORY_D1_DIAGNOSTIC_UNDERPOWERED',
            'C0_allowed':False, 'C0_note':'Even a diagnostic PASS still requires index/exposure audit and EX-B2/EX-C grants.',
            'paired_TRAIN_retention_pass':passed, 'diagnostic_positive_families':len(pos),'diagnostic_negative_families':len(neg),
            'positive_family_macro_retention':sum(pos)/len(pos) if pos else None,
            'negative_family_macro_false_effect':sum(neg)/len(neg) if neg else None,
            'threshold_calibrated_on_TRAIN_only':threshold,
            'family_results':dict(per), 'statistical_unit':'connected family; correlated frame fractions descriptive only'}


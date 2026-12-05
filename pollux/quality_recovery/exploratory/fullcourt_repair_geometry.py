"""Prospective full-court adapter; old EX-B geometry/files remain immutable.

No IO, model or fitting on import. Native labels and image-only predicted
readouts are separate APIs. The old, verified temporal/family reductions are
reused with explicit geometry callbacks, without mutating their globals.
"""
from types import FunctionType

DETECTOR = dict(native_xyxy=[0,34,160,194],fraction_min=.025,
    palette_residual_max=.06,mixture_slack=.02,min_component_pixels=1,
    max_component_pixels=12,boundary_only='AMBIGUOUS_NOT_LOCALIZED',
    white_vs_paddle_fit_margin=1/255,
    calibration='fixed analytic palette; CAL source-only qualification; no candidate fitting')


def native_reference(image):
    import numpy as np
    import cv2
    if image.shape!=(210,160,3) or image.dtype!=np.uint8:raise ValueError('Native uint8 RGB210x160 required')
    mask=np.all(image==236,axis=2);mask[:34]=False;mask[194:]=False
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),connectivity=8)
    boxes=[]
    for i in range(1,count):
        x,y,w,h,area=map(int,stats[i]);boxes.append([x,y,x+w,y+h])
    if len(boxes)!=1:
        return dict(status='NO_VISIBLE_NATIVE_BALL' if not boxes else 'AMBIGUOUS_NATIVE_COMPONENTS',
                    boxes=boxes,center=None,white_pixels=int(mask.sum()))
    x0,y0,x1,y1=boxes[0]
    return dict(status='VISIBLE',boxes=boxes,center=[(x0+x1)*.5*64/160,(y0+y1)*.5*64/210],white_pixels=int(mask.sum()))


def native_center(image):return native_reference(image)['center']


def image_readout(image):
    """RGB-only detector: no native label, ROI, action, future or family input.

    A white/brown/black convex palette accounts for fractional black court
    boundaries after INTER_AREA. Components confined to fractional boundary
    rows remain ambiguous, because outside-court white cannot be localized from
    the resized pixel alone. This policy is frozen before any real evaluation.
    """
    import numpy as np
    import cv2
    if image.shape!=(3,64,64):raise ValueError('Image-only CHW64 required')
    value=image.astype(np.float64)/(255 if image.dtype==np.uint8 else 1)
    if not np.isfinite(value).all():raise ValueError('Finite detector input')
    rgb=value.transpose(1,2,0)
    palette=np.asarray([[236,144],[236,72],[236,17]],np.float64)/255
    coefficients=rgb@np.linalg.pinv(palette).T
    white,brown=coefficients[...,0],coefficients[...,1]
    residual=np.abs(rgb-coefficients@palette.T).max(-1)
    # A faint green paddle edge can fit a white/brown line tolerably. Require
    # the white explanation to beat explicit non-ball palette mixtures, rather
    # than relying on a central crop to hide the paddle. These hypotheses use
    # image colors only, with no reference position or learned target features.
    nonball=np.full((64,64),np.inf)
    for paddle in ((92,186,92),(213,130,74)):
        alternative=np.stack((np.array(paddle,np.float64),np.array((144,72,17),np.float64)),axis=1)/255
        coef=rgb@np.linalg.pinv(alternative).T
        admissible=(coef.min(-1)>=-DETECTOR['mixture_slack'])&(coef.sum(-1)<=1+DETECTOR['mixture_slack'])
        err=np.abs(rgb-coef@alternative.T).max(-1)
        nonball=np.minimum(nonball,np.where(admissible,err,np.inf))
    valid=(white>=DETECTOR['fraction_min'])&(brown>=-DETECTOR['mixture_slack'])&(
        white+brown<=1+DETECTOR['mixture_slack'])&(residual<=DETECTOR['palette_residual_max'])&(
        residual+DETECTOR['white_vs_paddle_fit_margin']<nonball)
    court=np.zeros((210,160),np.float32);court[34:194]=1
    support=cv2.resize(court,(64,64),interpolation=cv2.INTER_AREA)
    valid&=support>0
    count,labels,stats,_=cv2.connectedComponentsWithStats(valid.astype(np.uint8),connectivity=8)
    centers=[];boundary=[];oversized=[]
    for i in range(1,count):
        area=int(stats[i,cv2.CC_STAT_AREA]);pixels=labels==i;ys,xs=np.nonzero(pixels)
        if not (DETECTOR['min_component_pixels']<=area<=DETECTOR['max_component_pixels']):
            oversized.append(dict(area=area,box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]));continue
        if not np.any(support[pixels]>=1-1e-6):
            boundary.append(dict(area=area,box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]));continue
        weights=np.maximum(white[ys,xs],0)
        centers.append([float(np.average(xs+.5,weights=weights)),float(np.average(ys+.5,weights=weights))])
    return dict(centers=centers,boundary_ambiguous=boundary,oversized_artifacts=oversized,
                status='UNIQUE' if len(centers)==1 and not boundary else
                       'MULTIPLE' if len(centers)>1 else 'UNRESOLVED_BOUNDARY' if boundary else 'MISSING')


def image_candidates(image):
    r=image_readout(image)
    # A boundary component cannot be resolved by choosing whichever is nearest
    # a reference. Returning no unique candidate preserves that uncertainty.
    return [] if r['boundary_ambiguous'] else r['centers']


def reconstruction_masks(native):
    """Source-only projected object supports plus full remaining image.

    Partial projection can make two object supports overlap in one64px cell.
    Each named class has an explicit fixed weight; background is their disjoint
    complement and includes all wrong-location artifacts/HUD/borders.
    """
    import numpy as np
    import cv2
    if native.shape!=(210,160,3):raise ValueError('Native source geometry')
    colors={'ball':(236,236,236),'player':(92,186,92),'opponent':(213,130,74)}
    masks={}
    for name,color in colors.items():
        raw=np.all(native==np.array(color,np.uint8),axis=2);raw[:34]=False;raw[194:]=False
        masks[name]=cv2.resize(raw.astype(np.float32),(64,64),interpolation=cv2.INTER_AREA)>0
    masks['background']=~(masks['ball']|masks['player']|masks['opponent'])
    return masks


def analyze_saved_contexts(records,arrays,calibration,check=lambda:None,reserve=lambda *a:None):
    """Reuse old science reductions with new source/detector geometry only."""
    from . import context_diagnostics as old
    # The byte-bound old source and globals are never edited or monkey-patched.
    feature_globals={**old.past_features.__globals__,'native_center':native_center,'image_candidates':image_candidates}
    base_features=FunctionType(old.past_features.__code__,feature_globals,old.past_features.__name__,old.past_features.__defaults__,old.past_features.__closure__)
    def features(native,rgb64,decoded):
        result=base_features(native,rgb64,decoded)
        result['native_reference_status']=[native_reference(x)['status'] for x in native]
        return result
    globals_copy={**old.analyze_contexts.__globals__,'past_features':features,'calibration_quality':source_calibration_quality}
    analyze=FunctionType(old.analyze_contexts.__code__,globals_copy,old.analyze_contexts.__name__,old.analyze_contexts.__defaults__,old.analyze_contexts.__closure__)
    result=analyze(records,arrays,calibration,check=check,reserve=reserve)
    result['prospective_fullcourt_detector']=DETECTOR
    result['historical_context_result_modified']=False
    result['source_reference_limitations']='Native RGB-visible labels; no physical full-state absence claim; fractional-only predicted component is unresolved'
    return result


def source_calibration_quality(records,calibration):
    """Same numeric thresholds; ambiguous truth never becomes an absence."""
    from .context_diagnostics import vector_distance
    tp=fp=fn=visible=absent=ambiguous=0;errors=[]
    for r in records:
        if r['family_id'] not in calibration:continue
        f=r['features']
        for status,truth,candidates in zip(f['native_reference_status'],f['tracks']['native'],f['candidates']['rgb64']):
            if status=='AMBIGUOUS_NATIVE_COMPONENTS':ambiguous+=1;continue
            if status=='NO_VISIBLE_NATIVE_BALL':absent+=1;fp+=len(candidates);continue
            visible+=1;distances=[vector_distance(truth,c) for c in candidates]
            if distances and min(distances)<=2:
                tp+=1;fp+=len(distances)-1;errors.append(min(distances))
            else:fn+=1;fp+=len(distances)
    precision=tp/(tp+fp) if tp+fp else None;recall=tp/(tp+fn) if tp+fn else None
    error=sum(errors)/len(errors) if errors else None
    return dict(true_positive=tp,false_positive_components=fp,false_negative=fn,visible=visible,
        no_visible_native_ball=absent,native_ambiguous_excluded=ambiguous,
        precision=precision,recall=recall,mean_center_error=error,
        reliable=bool(visible>=20 and precision is not None and precision>=.95 and recall is not None and recall>=.95 and error is not None and error<=1),
        absence_specificity='OBSERVABLE_RGB_ONLY' if absent else 'NOT_MEASURED')

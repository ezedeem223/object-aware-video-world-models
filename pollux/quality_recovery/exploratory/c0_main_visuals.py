"""Fixed source/controls/initial/final examples, including every registered case."""
from . import c0_main_common as c
from .c0_contracts import require


def make_visuals(data,ref,p,registry,predictions,metrics,meter):
    import numpy as np
    from PIL import Image,ImageDraw
    out=c.STUDY/'figures';out.mkdir();index=[]
    def tile(array,scale):
        value=array if array.dtype==np.uint8 else np.rint(np.clip(array,0,1)*255).astype(np.uint8)
        return Image.fromarray(value.transpose(1,2,0),'RGB').resize((64*scale,64*scale),resample=Image.Resampling.NEAREST)
    for n,r in enumerate(registry['cases']):
        meter.reserve('png_figures');rid,parent,pair,h=r['root_id'],r['parent'],r['pair'],r['h'];a,b=pair.split('_vs_');i=data.parents[rid,parent]['cache_row']
        canvas=Image.new('RGB',(528,1712),'white');draw=ImageDraw.Draw(canvas)
        draw.text((8,6),f'{rid[:16]} parent{parent} {pair} H{h} | TRAIN only',fill='black')
        draw.text((8,22),'Full RGB64, nearest-neighbor display. No measured pixels cropped.',fill='black')
        m=next(x for x in metrics if x['method']=='final' and x['root_id']==rid and x['parent']==parent and x['pair']==pair and x['h']==h)
        draw.text((8,38),f"G={m.get('assignment_gain')} MAE={m.get('matched_MAE')}",fill='black')
        names=['Source','Raw RGB copy','Same-code copy','Initialization','Final C0','True-code reconstruction reference']
        for row,name in enumerate(names):
            y=58+row*274;draw.text((8,y),name+' | '+a+' / '+b,fill='black')
            for column,arm in enumerate((a,b)):
                prefix=data.branch[rid,parent,arm]
                arrays=[ref[prefix+'__real'][h-1],ref['past__real'][i,-1],ref['past__decoded'][i,-1],
                        predictions['initial',(rid,parent,arm)]['frames'][0,h-1],predictions['final',(rid,parent,arm)]['frames'][0,h-1],ref[prefix+'__decoded'][h-1]]
                canvas.paste(tile(arrays[row],4),(8+column*260,y+16))
        name=f'figures/case_{n:02d}_{rid[:12]}_p{parent}_{pair}_h{h}.png';canvas.save(c.STUDY/name)
        index.append(dict(file=name,root_id=rid,parent=parent,pair=pair,h=h,anchor=r['anchor'],final_measurement=m,
            displayed_pixels_not_used_for_metrics=True))
    gifs=[]
    for n,key in enumerate(p['gif_case_keys']):
        meter.reserve('gif_figures');rid,parent,pair,h=key;a,b=pair.split('_vs_');frames=[]
        for t in range(32):
            canvas=Image.new('RGB',(400,304),'white');draw=ImageDraw.Draw(canvas)
            draw.text((4,4),f'{rid[:12]} p{parent} {pair} h{t+1}',fill='black')
            draw.text((4,18),'Source | Initial | Final; ordinary video includes score transitions',fill='black')
            for row,arm in enumerate((a,b)):
                prefix=data.branch[rid,parent,arm]
                for col,image in enumerate((ref[prefix+'__real'][t],predictions['initial',(rid,parent,arm)]['frames'][0,t],predictions['final',(rid,parent,arm)]['frames'][0,t])):
                    canvas.paste(tile(image,2),(4+col*132,36+row*132))
            frames.append(canvas)
        name=f'figures/rollout_{n:02d}_{rid[:12]}_p{parent}_{pair}.gif'
        frames[0].save(c.STUDY/name,save_all=True,append_images=frames[1:],duration=70,loop=0,optimize=False)
        meter.reserve('gif_metadata_reads')
        with Image.open(c.STUDY/name) as encoded:
            count=encoded.n_frames;duration=0
            for frame in range(count):encoded.seek(frame);duration+=encoded.info.get('duration',0)
        gifs.append(dict(file=name,case_key=key,source_timepoints=32,encoded_frames=count,total_duration_ms=duration,
            consecutive_identical_frames_may_be_coalesced=True,visual_playback_ms_per_timepoint=70,ordinary_not_strict_prescore_H32=True))
    require(len(index)==39,'Every fixed positive/negative visual case included')
    c.output(c.STUDY/'FIGURE_INDEX.json',dict(figures=index,gifs=gifs,selection='All39 fixed cases; first registered anchor per positive family and first2 negative families for GIFs',
        no_selected_best_of_N=True,not_a_calibrated_trajectory_readout=True))

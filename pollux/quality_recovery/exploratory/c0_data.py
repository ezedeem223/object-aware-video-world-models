"""Reconstruct exact native21/20 batches from lawful existing cached codes."""
from .c0_contracts import require,native_valid
from . import c0_common as c

FIELDS=('codes','actions','rewards','terminated','truncated')


class Data:
    def __init__(self,arrays,p):
        self.arrays=arrays;self.p=p
        self.spec={s['root_id']:s for s in p['sources']}
        self.parents={(r['root_id'],r['parent']):r for r in p['parents']}
        self.natural={r['root_id']:r['prefix'] for r in p['archives'].values() if r['kind']=='NATURAL'}
        self.branch={(r['root_id'],r['parent'],r['arm']):r['prefix'] for r in p['archives'].values() if r['kind']=='BRANCH'}

    def array(self,prefix,field):return self.arrays[prefix+'__'+field]

    def arm(self,rid,parent,arm):
        prefix=self.branch[rid,parent,arm]
        return {field:self.array(prefix,field) for field in FIELDS}

    def validate(self):
        import numpy as np
        for rid,prefix in self.natural.items():
            n=self.spec[rid]['natural_steps'];z=self.array(prefix,'codes')
            require(z.shape==(n+1,16) and z.dtype.kind in 'iu' and z.min()>=0 and z.max()<64,'Native natural cached code schema')
            for name in FIELDS[1:]:require(self.array(prefix,name).shape==(n,),'Natural transition-label alignment')
        for (rid,parent,arm),prefix in self.branch.items():
            r=self.parents[rid,parent];z=self.array(prefix,'codes');n=len(z)
            require(z.shape==(n,16) and z.dtype.kind in 'iu' and z.min()>=0 and z.max()<64,'Native branch cached code schema')
            for name in FIELDS[1:]:require(self.array(prefix,name).shape==(n,),'Branch transition-label alignment')
            require(self.array(prefix,'actions').tolist()==r['arm_actions'][arm][:n],'Exact registered branch action tape')
            natural=self.natural[rid];t=r['elapsed']
            require(self.array(natural,'actions')[t-4:t].tolist()==r['past4_actions'],'Exact observed history action tape')
        for key,value in self.arrays.items():
            require(value.dtype.kind in 'biuf' and np.isfinite(value).all(),'Finite numeric source-owned cache')
            if key.endswith('__actions'):require(value.dtype.kind in 'iu' and np.isin(value,range(6)).all(),'Native integer six-action vocabulary')
            if key.endswith(('__terminated','__truncated')):require(np.isin(value,[0,1]).all(),'Genuine boolean boundary labels')
        require(self.arrays['past__codes'].shape==(62,5,16),'Exact62 cached five-frame contexts')
        require(self.arrays['past__codes'].dtype.kind in 'iu' and np.isin(self.arrays['past__codes'],range(64)).all(),'Original cached past token vocabulary')

    def window(self,owner):
        import numpy as np
        rid=owner['root_id'];stream=owner['stream'];start=int(owner['start'])
        if stream=='NATURAL':
            prefix=self.natural[rid]
            result={'tokens':self.array(prefix,'codes')[start:start+21]}
            for field in FIELDS[1:]:result[field]=self.array(prefix,field)[start:start+20]
        else:
            require(stream=='BRANCH','Fixed native/branch index only')
            parent=int(owner['parent']);r=self.parents[rid,parent];a=self.arm(rid,parent,owner['arm']);t=r['elapsed'];offset=start+4
            require(offset>=0,'No negative source-array indexing')
            grids=np.concatenate([self.arrays['past__codes'][r['cache_row']],a['codes']])
            result={'tokens':grids[offset:offset+21]}
            for field in FIELDS[1:]:
                history=self.array(self.natural[rid],field)[t-4:t]
                joined=np.concatenate([history,a[field]])
                result[field]=joined[offset:offset+20]
        require(result['tokens'].shape==(21,16),'Every model target has a genuine cached successor')
        require(all(result[field].shape==(20,) for field in FIELDS[1:]),'Exactly20 native action/reward/end labels')
        result['valid']=native_valid(result['terminated'],result['truncated'])
        require(any(result['valid']),'No empty native target stratum')
        return result

    def same_window(self,left,right):
        import numpy as np
        return all(np.array_equal(left[k],right[k]) for k in ('tokens','actions','rewards','terminated','truncated'))

    def batch(self,rows,indices):
        import numpy as np
        windows=[self.window(rows[i]) for i in indices]
        return {k:np.stack([r[k] for r in windows]) for k in ('tokens','actions','rewards','terminated','truncated')}


def materialize(p,meter):
    """One authorized source-cache read; no encoder or raw source access."""
    tokens={};geometry={}
    for name,spec in p['archives'].items():
        arrays=c.load_members(c.ROOT/name,p['input_identities'][name],spec['members'],meter,'source')
        prefix=spec['prefix']
        for field,value in arrays.items():
            dest=tokens if field in FIELDS or (spec['kind']=='PAST' and field=='codes') else geometry
            dest[prefix+'__'+field]=value
    data=Data(tokens,p);data.validate();validate_geometry(geometry,p)
    ti=c.save_arrays(c.STUDY/'TOKEN_CACHE.npz',tokens,meter)
    gi=c.save_arrays(c.STUDY/'SOURCE_GEOMETRY_CACHE.npz',geometry,meter)
    c.output(c.STUDY/'CACHE_RECEIPT.json',dict(tokens=ti,geometry=gi,token_members=len(tokens),geometry_members=len(geometry),
             token_bytes=sum(v.nbytes for v in tokens.values()),geometry_bytes=sum(v.nbytes for v in geometry.values()),
             no_reencoding=True,original_source_archive_opens=0))
    return data,geometry


def load_prepared(p,meter,*,geometry=False):
    receipt=c.read(c.STUDY/'CACHE_RECEIPT.json')
    names=p['token_cache_members']
    arrays=c.load_members(c.STUDY/'TOKEN_CACHE.npz',receipt['tokens'],names,meter,'prepared')
    data=Data(arrays,p);data.validate()
    if not geometry:return data
    images=c.load_members(c.STUDY/'SOURCE_GEOMETRY_CACHE.npz',receipt['geometry'],p['geometry_cache_members'],meter,'geometry')
    validate_geometry(images,p)
    return data,images


def validate_geometry(images,p):
    """Shapes/ranges only, using already permitted cached members."""
    import numpy as np
    for spec in p['archives'].values():
        names=set(spec['members'])-set(FIELDS)
        if spec['kind']=='PAST':names={'real','native','decoded'}
        shape=(62,5) if spec['kind']=='PAST' else (16,)
        for name in names:
            value=images[spec['prefix']+'__'+name]
            tail=(210,160,3) if name in ('native','native_reference') else (3,64,64)
            require(value.shape==shape+tail,'Bound source-geometry cached shape')
            if name=='decoded':require(value.dtype.kind=='f' and np.isfinite(value).all() and value.min()>=0 and value.max()<=1,'Finite original-D1 decoded RGB01')
            else:require(value.dtype==np.uint8,'Unmodified uint8 native/source RGB')

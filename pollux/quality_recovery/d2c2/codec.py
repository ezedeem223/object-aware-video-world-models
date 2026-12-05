"""Joint scratch CNN -> FSQ[8,8,8] -> CNN, discrete 8x8 interface.

FSQ: Mentzer et al., arXiv:2309.15505. Explicit even-level zero-centred
atanh shift convention, nearest-even rounding, straight-through derivative.
CNN residual/attention structure follows the MIT Simulusion lineage; this
module does not import or modify its old model or a learned VQ codebook.
"""
import torch
from torch import nn
from torch.nn import functional as F


def check_ids(ids):
    if ids.dtype not in (torch.uint8,torch.uint16,torch.int16,torch.int32,torch.int64):raise ValueError('Integer IDs only')
    value=ids.to(torch.int64)
    if value.numel() and (value.min()<0 or value.max()>511):raise ValueError('FSQ ID outside0..511')
    return value


class FSQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('levels',torch.tensor([8,8,8],dtype=torch.int64))
        self.register_buffer('basis',torch.tensor([1,8,64],dtype=torch.int64))
        self.register_buffer('half_width',torch.tensor([4.,4.,4.]))
        self.register_buffer('bound_half',torch.tensor([3.4965]*3))
        self.register_buffer('shift',torch.atanh(torch.tensor([.5/3.4965]*3)))
    def forward(self,z):
        if z.dtype!=torch.float32 or z.shape[1]!=3 or not torch.isfinite(z).all():raise ValueError('FP32 finite BCHW3 FSQ input')
        h=self.bound_half.view(1,3,1,1);shift=self.shift.view(1,3,1,1)
        bounded=torch.tanh(z+shift)*h-.5
        rounded=bounded.round()
        q=(bounded+(rounded-bounded).detach())/self.half_width.view(1,3,1,1)
        digits=rounded.detach().to(torch.int64)+4
        ids=(digits*self.basis.view(1,3,1,1)).sum(1)
        return q,check_ids(ids)
    def inverse(self,ids):
        ids=check_ids(ids).to(self.basis.device)
        if ids.ndim==2 and ids.shape[-1]==64:ids=ids.reshape(-1,8,8)
        if ids.ndim!=3 or ids.shape[1:]!=(8,8):raise ValueError('B8x8 or B64 ID grid required')
        digits=(ids[:,None]//self.basis.view(1,3,1,1))%self.levels.view(1,3,1,1)
        return (digits.to(torch.float32)-4)/self.half_width.view(1,3,1,1)


class Residual(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.net=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):return x+self.net(x)


class SpatialAttention(nn.Module):
    def __init__(self,width=64):
        super().__init__();self.norm=nn.GroupNorm(8,width);self.qkv=nn.Conv2d(width,3*width,1);self.proj=nn.Conv2d(width,width,1)
    def forward(self,x):
        b,d,h,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,3,d,h*w).unbind(1)
        y=F.scaled_dot_product_attention(q.transpose(1,2)[:,None],k.transpose(1,2)[:,None],v.transpose(1,2)[:,None],dropout_p=0.0)
        return x+self.proj(y[:,0].transpose(1,2).reshape(b,d,h,w))


class D2(nn.Module):
    config=dict(kind='JOINT_CNN_FSQ_CNN',width=64,downsamples=3,residual_blocks_per_stage=2,feature_norm='GroupNorm8',activation='SiLU',attention_resolutions=[16,8],levels=[8,8,8],grid=[8,8],vocabulary=512,quantized_channels=3,output='sigmoid_RGB01',fsq_shift='atanh_zero_center_even',rounding='nearest_even',bypass=False)
    def __init__(self,meter=None):
        super().__init__();self.meter=meter
        enc=[]
        for i in range(3):
            enc.extend([nn.Conv2d(3 if i==0 else 64,64,3,stride=2,padding=1),Residual(),Residual()])
            if i>=1:enc.append(SpatialAttention())
        enc.append(nn.Conv2d(64,3,1));self.encoder=nn.Sequential(*enc);self.fsq=FSQ()
        dec=[nn.Conv2d(3,64,1),Residual(),Residual(),SpatialAttention()]
        for i in range(3):
            dec.extend([nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(64,64,3,padding=1),Residual(),Residual()])
            if i==0:dec.append(SpatialAttention())
        dec.extend([nn.Conv2d(64,3,3,padding=1),nn.Sigmoid()]);self.decoder=nn.Sequential(*dec)
    def encode(self,x):
        if x.dtype!=torch.float32 or x.ndim!=4 or x.shape[1:]!=(3,64,64) or not torch.isfinite(x).all() or x.min()<0 or x.max()>1:raise ValueError('Finite FP32 B3x64x64 RGB01 required')
        if self.meter:self.meter.reserve('D2_encoder_forwards')
        return self.fsq(self.encoder(x))
    def decode_quantized(self,q):
        if q.ndim!=4 or q.shape[1:]!=(3,8,8):raise ValueError('Quantized three-channel8x8 lattice')
        if self.meter:self.meter.reserve('D2_decoder_forwards')
        return self.decoder(q)
    def decode(self,ids):return self.decode_quantized(self.fsq.inverse(ids))
    def forward(self,x):
        q,ids=self.encode(x)
        return self.decode_quantized(q),ids


def disk_ids(ids):
    """Validate before narrowing; uint8 silently loses IDs256..511."""
    import numpy as np
    value=check_ids(ids).detach().cpu().numpy()
    return value.astype(np.uint16)


def collate_ids(arrays,*,device='cpu'):
    """Validate disk IDs, then explicitly place int64 IDs on the consumer device.

    NumPy sharing always starts on CPU, even after set_default_device('cuda').
    The default keeps the dataset/collator on CPU; model consumers must name
    their device. No float conversion or narrowing is used for K512 IDs.
    """
    import numpy as np
    value=np.stack(arrays)
    if value.dtype.kind not in 'iu' or (value.size and (value.min()<0 or value.max()>511)):raise ValueError('Disk integer ID validation before tensor conversion')
    return torch.from_numpy(value.astype(np.int64)).to(device=device,dtype=torch.int64)

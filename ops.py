"""Tensor operations for VOVR Fast. Comfy IMAGE is THWC, LATENT samples are BCTHW."""
from collections import OrderedDict
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from comfy.utils import ProgressBar
from comfy.model_management import throw_exception_if_processing_interrupted as check
from .weights import CFG, activate
from .backbones.tae_bi import StreamingTAEBi
from .backbones.tae_bi_lr import StreamingLRDecoder, LRCondDecoder
from .backbones.wan_vsr_dit import chunk_attention_ranges

MEAN, STD = [torch.tensor(CFG['latents_'+k]).view(1,16,1,1,1) for k in ('mean','std')]


def resize(images, scale):
    if scale == 1:
        return images[..., :3]
    t,h,w,_ = images.shape
    out = torch.empty((t,h*scale,w*scale,3),device='cpu')
    bar = ProgressBar(t)
    for i, image in enumerate(images):
        check()
        x = image[...,:3].movedim(-1,0)[None].float()
        out[i] = F.interpolate(x,scale_factor=scale,mode='bilinear',align_corners=False)[0].movedim(0,-1)
        bar.update(1)
    return out


def validate(images):
    t,h,w,c = images.shape
    if not 1 <= t <= 4093 or min(h,w)<16 or c<3:
        raise ValueError('VOVR needs 1–4093 RGB frames at least 16×16. Split long videos into shorter clips.')
    return (t,h,w)


def frame(images, index, device):
    x = images[min(index,len(images)-1),:,:,:3].movedim(-1,0)[None].to(device,torch.float32)*2-1
    return F.pad(x,(0,(-x.shape[3])%16,0,(-x.shape[2])%16),mode='reflect')


def nlatent(t):
    return 1+(t+2)//4


def axis(length, size, overlap):
    if length <= size:
        return [0]
    starts = list(range(0,length-size+1,size-overlap))
    if starts[-1] != length-size:
        starts.append(length-size)
    return starts


def feather(starts, i, size, scale):
    w = torch.ones(size)
    for j in (i-1,i+1):
        if not 0 <= j < len(starts):
            continue
        n = size-abs(starts[i]-starts[j])//scale
        if n>0:
            ramp = 0.5-0.5*torch.cos(torch.linspace(0,torch.pi,n+2)[1:-1])
            if j<i:
                w[:n] = torch.minimum(w[:n],ramp)
            else:
                w[-n:] = torch.minimum(w[-n:],ramp.flip(0))
    return w


@dataclass
class Grid:
    shape: tuple
    tile: int
    overlap: int

    def __post_init__(self):
        if self.tile%16 or self.overlap%16 or not 0<=self.overlap<self.tile:
            raise ValueError('Tile and overlap must be multiples of 16, with 0 ≤ overlap < tile.')
        t,h,w = self.shape
        self.h, self.w = (h+15)//16*16, (w+15)//16*16
        self.ys, self.xs = [axis(d,self.tile,self.overlap) for d in (self.h,self.w)]
        self.coords = [(i,j) for i in range(len(self.ys)) for j in range(len(self.xs))]
        self.chunks = chunk_attention_ranges(nlatent(t),CFG['chunk_attn_sizes'])

    def region(self, ij, scale=1):
        i,j = ij
        y,x = self.ys[i]//scale,self.xs[j]//scale
        return slice(y,y+min(self.h,self.tile)//scale),slice(x,x+min(self.w,self.tile)//scale)

    def weight(self, ij, scale=1):
        i,j = ij
        return (feather(self.ys,i,min(self.h,self.tile)//scale,scale)[:,None] *
                feather(self.xs,j,min(self.w,self.tile)//scale,scale)[None,:])


@torch.inference_mode()
def encode(encoder, images):
    shape = validate(images)
    count = nlatent(shape[0])*4-3
    model, device = activate(encoder)
    state = StreamingTAEBi(model)
    bar = ProgressBar(count)
    zs = []
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for i in range(count):
            check()
            zs.extend(z.cpu() for z in state.encode(frame(images,i,device)))
            bar.update(1)
        zs.extend(z.cpu() for z in state.flush_encoder())
    return {'samples':(torch.stack(zs,2)-MEAN)/STD,'vovr_shape':shape}


@torch.inference_mode()
def condition(vision, images, tile_size, tile_overlap, batch_size):
    shape = validate(images)
    grid = Grid(shape,tile_size,tile_overlap)
    model, device = activate(vision)
    mean = torch.tensor([.485,.456,.406],device=device).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225],device=device).view(1,3,1,1)
    count = nlatent(shape[0])
    bar = ProgressBar(len(grid.coords)*count)
    tokens = torch.empty((len(grid.coords),len(grid.chunks),1024,768),device='cpu')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        for b in range(0,len(grid.coords),batch_size):
            batch = grid.coords[b:b+batch_size]
            history = {}
            for k,(start,end,lo) in enumerate(grid.chunks):
                history = {i:v for i,v in history.items() if i>=lo}
                for i in range(start,end):
                    check()
                    canvas = frame(images,max(0,4*i-3),device)
                    x = torch.cat([canvas[:,:,y,x] for y,x in map(grid.region,batch)])
                    x = (x*.5+.5-mean)/std
                    history[i] = model(F.interpolate(x,(448,448),mode='bicubic',align_corners=False))
                    bar.update(len(batch))
                tokens[b:b+len(batch),k] = torch.stack(list(history.values()),1).mean(1).cpu()
    return [[tokens.flatten(0,1),{'vovr_grid':(shape,tile_size,tile_overlap)}]]


@torch.inference_mode()
def sample(model, latent, conditioning, seed):
    if len(conditioning)!=1 or 'vovr_grid' not in conditioning[0][1]:
        raise ValueError('Connect VOVR Conditioning directly, not text conditioning.')
    cond,meta = conditioning[0]
    grid = Grid(*meta['vovr_grid'])
    z = latent['samples']
    if latent.get('vovr_shape')!=grid.shape or tuple(z.shape)!=(1,16,nlatent(grid.shape[0]),grid.h//8,grid.w//8):
        raise ValueError('Encode and Conditioning must receive the same resized video.')
    dit,device = activate(model)
    cond = cond.reshape(len(grid.coords),len(grid.chunks),1024,768)
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(z.shape,device=device,generator=rng,dtype=torch.float32)
    total = torch.zeros_like(z,device='cpu',dtype=torch.float32)
    weights = torch.zeros(z.shape[-2:])
    bar = ProgressBar(len(grid.coords)*len(grid.chunks))
    t = torch.ones(1,device=device)
    for b,ij in enumerate(grid.coords):
        y,x = grid.region(ij,8)
        weight = grid.weight(ij,8)
        weights[y,x] += weight
        cache = dit.new_kv_cache()
        for k,(a,e,_) in enumerate(grid.chunks):
            check()
            eps = noise[:,:,a:e,y,x]
            inp = torch.cat([z[:,:,a:e,y,x].to(device),eps],1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                u = dit(inp,t,cond[b:b+1,k:k+1].to(device),kv_cache=cache,frame_offset=a,write_kv_cache=True)
            total[:,:,a:e,y,x] += (eps-u).cpu()*weight
            bar.update(1)
    return {'samples':total.div_(weights),'vovr_shape':grid.shape,'vovr_tiles':(grid.tile,grid.overlap)}


class _TileReference:
    """Per-tile, two-window LRU. Never keep slices of the full GPU canvas."""
    def __init__(self, images, y, x, device):
        self.images = images[:, y, x, :3]
        self.device = device
        h, w = y.stop - y.start, x.stop - x.start
        self.pad = (0, w - self.images.shape[2], 0, h - self.images.shape[1])
        # Up to 16 frames per upload, ~24 MiB per window for 512 or 1024 tiles.
        self.batch = max(1, min(16, (24 << 20) // (h * w * 3 * 2)))
        self.windows = OrderedDict()

    def __call__(self, index):
        # Temporal padding repeats the last real frame; reflect only the spatial edges.
        index = min(index, len(self.images) - 1)
        key, offset = divmod(index, self.batch)
        if key not in self.windows:
            check()
            if len(self.windows) >= 2:
                self.windows.popitem(last=False)
            start = key * self.batch
            crop = self.images[start:start+self.batch].contiguous()
            tile = crop.to(self.device, torch.float32).movedim(-1, 1) * 2 - 1
            if any(self.pad):
                tile = F.pad(tile, self.pad, mode='reflect')
            self.windows[key] = tile.half()
        self.windows.move_to_end(key)
        return self.windows[key][offset:offset+1].float()


def decoded_frames(model, z, ref, y, x, device, tile_cache=True):
    if isinstance(model, LRCondDecoder):
        if tile_cache:
            reference = _TileReference(ref, y, x, device)
        else:
            def reference(i):
                return frame(ref,i,device)[:,:,y,x].half().float()
        state = StreamingLRDecoder(model,reference)
        for latent in z.unbind(2):
            yield from state.decode(latent)
        yield from state.flush()
    else:
        for f in model.decode_stream(z.split(1,2)):
            yield f[:,:,0]


@torch.inference_mode()
def decode(decoder, latent, reference=None, tile_cache=True):
    if 'vovr_shape' not in latent:
        raise ValueError('VOVR Decode needs VOVR latents.')
    grid = Grid(latent['vovr_shape'],*latent.get('vovr_tiles',(512,128)))
    t,h,w = grid.shape
    if isinstance(decoder.model,LRCondDecoder) and (reference is None or validate(reference)!=grid.shape):
        raise ValueError('LRDec needs the same resized IMAGE as VOVR Encode. FC-VAE needs no reference.')
    model,device = activate(decoder)
    out = torch.zeros(t,grid.h,grid.w,3,device='cpu')
    weights = torch.zeros(grid.h,grid.w)
    bar = ProgressBar(t*len(grid.coords))
    for ij in grid.coords:
        check()
        ly,lx = grid.region(ij,8)
        y,x = grid.region(ij)
        z = (latent['samples'][...,ly,lx].cpu()*STD+MEAN).contiguous().to(device)
        weight = grid.weight(ij)
        weights[y,x] += weight
        seen = 0
        with torch.autocast('cuda',dtype=torch.bfloat16):
            for f in decoded_frames(model,z,reference,y,x,device,tile_cache):
                check()
                if seen>=t:
                    break
                out[seen,y,x] += f[0].movedim(0,-1).float().cpu()*weight[...,None]
                seen += 1
                bar.update(1)
        if seen!=t:
            raise ValueError(f'Expected {t} decoded frames, got {seen}')
    out.div_(weights[...,None]).mul_(.5).add_(.5).clamp_(0,1)
    return out[:,:h,:w]

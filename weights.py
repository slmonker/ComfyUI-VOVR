"""Local-only model construction. No Torch Hub or external runner."""
from pathlib import Path
import json
from functools import partial
import torch
from torch import nn
import folder_paths
import comfy.model_management as mm
from comfy.model_patcher import ModelPatcher
from comfy.utils import load_torch_file
from .quant import set_dit_precision
from .backbones.wan_vsr_dit import WanVSRModel
from .backbones.lora_utils import inject_lora_into_wanmodel
from .backbones.tae_bi import TAEBi
from .backbones.tae_bi_lr import LRCondDecoder
from .backbones.autoencoder_kl_wan_future_cache import AutoencoderWan

CFG = json.loads((Path(__file__).parent / 'backbones/config.json').read_text())
SOURCES = {
    'dit': ('diffusion_models', ['vovr_dit_g02_2k_ema']),
    'encoder': ('vae', ['tae_bi_ema']),
    'decoder': ('vae', ['lrdec_4k_ema', 'fcvae_ema']),
    'vision': ('clip_vision', ['dinov2_vitb14']),
}


def choices(role):
    folder, stems = SOURCES[role]
    files = folder_paths.get_filename_list(folder)
    return [f for stem in stems for f in files if Path(f).name == stem+'.safetensors']


class DinoFeatures(nn.Module):
    """DINOv2 ViT-B/14, raw patch tokens through block 8 (no final norm)."""
    def __init__(self):
        super().__init__()
        from timm.models.vision_transformer import Block
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3,768,14,14)
        self.cls_token = nn.Parameter(torch.empty(1,1,768))
        self.pos_embed = nn.Parameter(torch.empty(1,1025,768))
        self.blocks = nn.Sequential(*(Block(768,12,qkv_bias=True,init_values=1.0,
            norm_layer=partial(nn.LayerNorm,eps=1e-6)) for _ in range(CFG['dino_layer']+1)))

    def forward(self, x):
        x = self.patch_embed.proj(x).flatten(2).transpose(1,2)
        x = torch.cat([self.cls_token.expand(x.shape[0],-1,-1), x],dim=1) + self.pos_embed
        return self.blocks(x)[:,1:]


def load(role, name, precision='fp32'):
    if name not in choices(role):
        raise ValueError(f'No compatible VOVR {role} file: {name}. See README.md.')
    path = folder_paths.get_full_path_or_raise(SOURCES[role][0],name)
    sd = load_torch_file(path,safe_load=True)
    if role == 'vision':
        from timm.layers.pos_embed import resample_abs_pos_embed
        sd['pos_embed'] = resample_abs_pos_embed(sd['pos_embed'],[32,32])
    with torch.device('meta'):
        if role == 'dit':
            model = WanVSRModel(chunk_attn_sizes=CFG['chunk_attn_sizes'])
            inject_lora_into_wanmodel(model,rank=CFG['lora_rank'])
        elif role == 'encoder':
            model = TAEBi(enc_lookahead='stage2',dec_lookahead='stage2',super_decoder=True)
        elif role == 'vision':
            model = DinoFeatures()
            sd = {k:sd[k] for k in model.state_dict()}
        elif Path(name).stem == 'lrdec_4k_ema':
            model = LRCondDecoder(dec_lookahead='stage2')
        else:
            model = AutoencoderWan(base_dim=96,z_dim=16,dim_mult=[1,2,4,4],num_res_blocks=2,
                                   temperal_downsample=[False,True,True])
    if role == 'dit':
        for key in list(sd):
            if key.endswith('.lora_down.weight'):
                prefix = key.removesuffix('lora_down.weight')
                for param in ('weight','bias'):
                    if prefix+param in sd:
                        sd[prefix+'base.'+param] = sd.pop(prefix+param)
    model.load_state_dict(sd,strict=True,assign=True)
    if role == 'dit':
        set_dit_precision(model, precision)
    model.eval().requires_grad_(False)
    return ModelPatcher(model,load_device=mm.get_torch_device(),offload_device=torch.device('cpu'))


def activate(patcher):
    device = patcher.load_device
    if device.type!='cuda' or not torch.cuda.is_bf16_supported():
        raise RuntimeError('VOVR Fast requires a CUDA device with BF16 support.')
    mm.throw_exception_if_processing_interrupted()
    mm.load_models_gpu([patcher],force_full_load=True)
    return patcher.model, device

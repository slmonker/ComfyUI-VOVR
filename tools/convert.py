"""Convert official VOVR Fast EMA and Meta DINOv2 weights, preserving exact tensor bytes."""
from pathlib import Path
import sys, json, hashlib, gc
import torch
from safetensors.torch import save_file, safe_open

FILES = {
    'tae_bi_ema.pt': ('vae/VOVR/tae_bi_ema', 'f7a3d49cb5458a314855eb2f78e90338101aa1f301725276d6724aadd0725414'),
    'lrdec_4k_ema.pt': ('vae/VOVR/lrdec_4k_ema', '7aa8adcf73dbaafed17e0e0daba26ba8820a29ba80aeffede48b032c28c09fbb'),
    'fcvae_ema.pt': ('vae/VOVR/fcvae_ema', '5a5a7a2d80ca51e2ce84d857b09e1fa3632441926589a88803904c829ba5d6d7'),
    'dinov2_vitb14_pretrain.pth': ('clip_vision/VOVR/dinov2_vitb14', '0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73'),
    'dit_g02_2k_ema.pt': ('diffusion_models/VOVR/vovr_dit_g02_2k_ema', '99faf81bca34ab6351fcce2a60f1d9b2299bdb7d4638a304e5fdeb35df1636fe'),
}

def convert(src, dst, sha):
    with src.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha:
            raise ValueError(f'Unexpected SHA256: {src}')
    ck = torch.load(src, map_location='cpu', mmap=True, weights_only=True)
    sd = {k:v.contiguous() for k,v in ck.get('ema',ck).items()}
    meta = {'source':src.name, 'sha256':sha, 'arch':json.dumps(ck.get('arch',{}))}
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp = dst.with_suffix('.partial') if not dst.exists() else dst
    if tmp != dst:
        save_file(sd,str(tmp),metadata=meta)
    with safe_open(str(tmp),framework='pt',device='cpu') as sf:
        assert set(sf.keys())==set(sd) and sf.metadata()==meta
        for k,t in sd.items():
            v=sf.get_tensor(k)
            if v.dtype!=t.dtype or v.shape!=t.shape or not torch.equal(t.reshape(-1).view(torch.uint8),v.reshape(-1).view(torch.uint8)):
                raise ValueError(k)
        del v
    if tmp != dst: tmp.rename(dst)
    print(dst,len(sd),'tensors verified',dst.stat().st_size,flush=True)

if __name__=='__main__':
    root,models=map(Path,sys.argv[1:])
    torch.set_num_threads(4)
    for name,(path,sha) in FILES.items():
        if (root/name).exists():
            convert(root/name,models/(path+'.safetensors'),sha)
            gc.collect()
        else: print('Missing:',name)

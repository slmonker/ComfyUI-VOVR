# ComfyUI-VOVR

AIwood 的 ComfyUI V3 节点，用于 [VOVR-Fast](https://github.com/PolyU-VCLab/VOVR) 视频修复与超分。支持 1× 原尺寸修复、2× / 4× 放大、LRDec 快速解码和 FC-VAE 完整解码。

**[Example Workflow · 示例工作流](example_workflows/VOVR-Fast-example.json)** · **[模型下载 · 夸克网盘](https://pan.quark.cn/s/5e3cc6d18182)**

## Example Workflow

[下载 VOVR-Fast-example.json](https://github.com/slmonker/ComfyUI-VOVR/raw/refs/heads/main/example_workflows/VOVR-Fast-example.json) 后拖入 ComfyUI。这个示例默认使用 **2× 放大、FC-VAE 解码**，空间分块为 512，重叠为 128。

1. 在 ComfyUI Manager 安装 [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)，提供 `VHS_LoadVideo` 和 `VHS_VideoInfo` 两个节点。
2. 在视频加载节点中把 `480.mp4` 换成自己的视频。按下方目录放置模型，检查四个加载节点的文件名。
3. 运行工作流。需要更快的预览时，可在 **VOVR Load Decoder** 切换到 `lrdec_4k_ema.safetensors`。

其他示例：[原生视频节点版（无需 VHS）](example_workflows/VOVR-Fast.json) · [API 示例](tools/VOVR-Fast.api.json) · [转换工具](tools/convert.py) · [上游模型](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/release)

## 安装

需要支持 V3 API 的 ComfyUI、CUDA 版 PyTorch、支持原生 BF16 的 NVIDIA 显卡。此插件按 BF16 运行。已测试环境为 Windows、ComfyUI 0.50.0、RTX 5090 D。使用已有的 ComfyUI PyTorch 环境。

Windows 便携版：在包含 `ComfyUI` 和 `python_embeded` 的根目录打开 PowerShell，运行：

```powershell
git clone https://github.com/slmonker/ComfyUI-VOVR.git ComfyUI/custom_nodes/ComfyUI-VOVR
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-VOVR\requirements.txt
```

其他环境请将仓库克隆进 `ComfyUI/custom_nodes`，用运行 ComfyUI 的 Python 安装依赖。准备权重后重启 ComfyUI，搜索 `VOVR`。

## 模型下载与放置

**[夸克网盘下载模型](https://pan.quark.cn/s/5e3cc6d18182)**。如果下载的是下列 `.safetensors` 文件，可以直接放入对应目录，跳过原始权重转换步骤。

仓库不含模型。已有转换好的 Safetensors 时按以下结构放置，保留文件名：

```text
ComfyUI/models/
├── diffusion_models/VOVR/
│   └── vovr_dit_g02_2k_ema.safetensors
├── vae/VOVR/
│   ├── tae_bi_ema.safetensors
│   ├── lrdec_4k_ema.safetensors
│   └── fcvae_ema.safetensors
└── clip_vision/VOVR/
    └── dinov2_vitb14.safetensors
```

**从原始权重转换**：将以下文件全部放入便携版根目录下的 `original` 文件夹，直接放在同一层：

- [VOVR release](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/release)：`dit_g02_2k_ema.pt`、`tae_bi_ema.pt`、`lrdec_4k_ema.pt`、`fcvae_ema.pt`。
- [Meta DINOv2 ViT-B/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)：`dinov2_vitb14_pretrain.pth`。

使用 Python 3.11 或以上版本执行：

```powershell
.\python_embeded\python.exe .\ComfyUI\custom_nodes\ComfyUI-VOVR\tools\convert.py .\original .\ComfyUI\models
```

转换工具校验已知版本的 SHA-256，提取 EMA，保留原始精度并核对每个张量。遇到 `Missing:` 请补齐对应的原始文件。若已有同名目标文件，工具只校验，不覆盖。原件和转换后的文件各约 6.87 GB。

## 使用原生视频节点版

拖入 [VOVR-Fast.json](example_workflows/VOVR-Fast.json)，在 **Load Video** 里选自己的视频，替换示例占位文件。若路径分隔符与系统不一致，请在四个加载节点重新选择模型。API 示例也需要替换输入文件名。

1. **VOVR Resize** 设定目标倍率。输出同时连接 **VOVR VAE Encode**、**VOVR DINOv2 Conditioning** 和 **VOVR VAE Decode** 的 `reference`。
2. **VOVR Load Encoder** 和 **VOVR Load DINOv2** 分别为编码和视觉条件提供模型。分块默认 512，重叠 128，按输出像素计算；显存紧张可先将 DINO 批次降为 1。
3. **VOVR Load DiT** 接 **VOVR Sampler**。使用专用单步采样和时序缓存，不需要文本条件或 KSampler。
4. **VOVR Load Decoder** 选择 `lrdec` 或 `fcvae`。LRDec 需要 `reference`，默认启用 `tile_cache` 缓存当前分块的参考帧；FC-VAE 不读取此输入。固定种子后，切换解码器可以复用采样缓存。
5. 用原生 **Create Video** 和 **Save Video** 保存，原始帧率和音频由示例工作流单独接回。

输入为按时间排列的 RGB 帧。建议先用短片试跑。分块和流式编解码仍需要内存容纳整批输入、条件和输出。模型端口为专用类型；`IMAGE`、`LATENT` 和 `CONDITIONING` 使用标准容器，请保留时序元数据。

## 来源

基于 PolyU-VCLab 的 [VOVR: Effective Vision-Only Video Restoration](https://github.com/PolyU-VCLab/VOVR/tree/c4120e381cb6dd20ad48749c9ff01fef6b6e1d67) 发布版及 [Meta DINOv2](https://github.com/facebookresearch/dinov2)。保留原作者署名。适配内容包括 ComfyUI 模型管理、SDPA、分块参考帧缓存和独立节点。只实现 Fast 路线，不含论文光流版。第三方代码和模型的使用遵循各自授权条件。

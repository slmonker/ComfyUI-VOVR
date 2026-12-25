# ComfyUI-VOVR

[简体中文](#安装) · [English guide](#english-guide)

用 AIwood 的 9 个 ComfyUI V3 节点修复视频。选择 **1×** 保留原始分辨率，或选择 **2× / 4×** 放大画面。[VOVR-Fast](https://github.com/PolyU-VCLab/VOVR) 从输入视频提取视觉条件，一步完成采样，无需文本提示词。

**Restore video at its original resolution or upscale it by 2× or 4×.** AIwood’s nine ComfyUI V3 nodes use VOVR-Fast to restore video in a single sampling step. The input frames guide the model, so no text prompt is needed.

**[示例工作流 · Example workflow](example_workflows/VOVR-Fast-example.json)** · **[模型下载 · Model download on Quark](https://pan.quark.cn/s/5e3cc6d18182)**

| 解码器 / Decoder | 使用建议 | When to use it |
| --- | --- | --- |
| LRDec | 快速预览。将缩放后的帧接到 `reference`，默认开启分块缓存。 | For quick previews, connect the resized frames to `reference`. Tile caching is enabled by default. |
| FC-VAE | 精细解码，速度较慢。可与 LRDec 共用采样结果。 | For finer detail, use the slower full decoder. Both decoders can share the same sampled latent. |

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

### 可选的 DiT 权重精度

在 **VOVR Load DiT** 中选择 `precision`。默认的 `fp32` 保留原始权重。旧工作流和省略此字段的 API 请求保持原有行为。无需下载额外的模型。

- `bf16` 将 Transformer 块中线性层的基础权重和 LoRA 分支转为 BF16。
- `int8` 按输出通道对基础权重做对称量化，LoRA 分支保留 BF16。运行时逐层反量化，可能比 `bf16` 慢。

转换在加载时进行，不改写磁盘文件。三种模式都需要支持 BF16 的 CUDA 设备。API 示例中可将节点 8 的 `inputs.precision` 设为 `"int8"`。

## 来源

基于 PolyU-VCLab 的 [VOVR: Effective Vision-Only Video Restoration](https://github.com/PolyU-VCLab/VOVR/tree/c4120e381cb6dd20ad48749c9ff01fef6b6e1d67) 发布版及 [Meta DINOv2](https://github.com/facebookresearch/dinov2)。保留原作者署名。适配内容包括 ComfyUI 模型管理、SDPA、分块参考帧缓存和独立节点。只实现 Fast 路线，不含论文光流版。第三方代码和模型的使用遵循各自授权条件。

## English guide

### Installation

Use ComfyUI with the V3 node API, CUDA-enabled PyTorch and an NVIDIA GPU with native BF16 support. The plugin was tested on Windows with ComfyUI 0.50.0 and an RTX 5090 D.

For Windows portable, open PowerShell in the directory containing both `ComfyUI` and `python_embeded`:

```powershell
git clone https://github.com/slmonker/ComfyUI-VOVR.git ComfyUI/custom_nodes/ComfyUI-VOVR
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-VOVR\requirements.txt
```

For other installations, clone the repository into `ComfyUI/custom_nodes/ComfyUI-VOVR` and install [requirements.txt](requirements.txt) with the Python interpreter that runs ComfyUI.

### Model files

[Download weights on Quark](https://pan.quark.cn/s/5e3cc6d18182). If you have the converted Safetensors files, place them as shown below and skip conversion. Keep the filenames unchanged so the loaders can find them.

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

Restart ComfyUI and search for `VOVR`. If a dropdown is empty, check the file path and name. If your operating system uses a different path separator, reselect the files in all four loaders.

### Convert the original checkpoints

Alternatively, place the following five files directly in an `original` folder next to `ComfyUI` and `python_embeded`:

- [VOVR release on Hugging Face](https://huggingface.co/VCLab-PolyU/VOVR/tree/main/release): `dit_g02_2k_ema.pt`, `tae_bi_ema.pt`, `lrdec_4k_ema.pt` and `fcvae_ema.pt`.
- [Meta DINOv2 ViT-B/14](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth): `dinov2_vitb14_pretrain.pth`.

Use Python 3.11 or later to run the [converter](tools/convert.py). For Windows portable, run this in the same PowerShell window:

```powershell
.\python_embeded\python.exe .\ComfyUI\custom_nodes\ComfyUI-VOVR\tools\convert.py .\original .\ComfyUI\models
```

The converter checks source SHA-256 hashes, preserves precision and verifies each tensor byte for byte. Existing output files are checked without being overwritten. If you see `Missing:`, add the named file and rerun the command. The original and converted sets each require about 6.87 GB.

### Choose a workflow

- **[VOVR-Fast-example.json](example_workflows/VOVR-Fast-example.json)** uses [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) for `VHS_LoadVideo` and `VHS_VideoInfo`. Install the extension, drag the JSON onto the canvas and replace `480.mp4` with your clip. The defaults are 2× and FC-VAE.
- **[VOVR-Fast.json](example_workflows/VOVR-Fast.json)** uses built-in ComfyUI video nodes. Select a clip in **Load Video**. VideoHelperSuite is optional for this workflow.
- **[API example](tools/VOVR-Fast.api.json):** replace the example filename with a video from your ComfyUI input folder before submitting the prompt.

### Restore a video

1. Set **VOVR Resize** to `1` to keep the original size, or `2` or `4` to upscale. Feed the same resized frames into **VOVR VAE Encode**, **VOVR DINOv2 Conditioning** and the decoder’s `reference` input.
2. Use **VOVR Load Encoder** and **VOVR Load DINOv2** to supply the encoder and vision models. Start with a tile size of 512 and overlap of 128 in output pixels. If VRAM runs low, try a DINO batch size of 1.
3. Connect **VOVR Load DiT** to **VOVR Sampler**. The dedicated sampler handles one-step restoration and temporal caching. Use it in place of KSampler.
4. In **VOVR Load Decoder**, choose `lrdec_4k_ema.safetensors` for previews or `fcvae_ema.safetensors` for a full decode. LRDec requires `reference` and enables `tile_cache` by default. FC-VAE ignores this input. Keep the seed fixed to reuse cached sampling results when switching decoders.
5. **VOVR VAE Decode** returns the restored frames. The example routes audio and frame rate separately into **Create Video**, then writes the result with **Save Video**.

Start with a short clip. Tiling and streaming reduce peak GPU memory, but the full frame batches, visual features and output still use system memory. Keep frames in chronological order and preserve temporal metadata in `LATENT` and `CONDITIONING`.

### Optional DiT weight precision

Select `precision` in **VOVR Load DiT**. The default `fp32` keeps the original weights. Existing workflows and API requests that omit this field keep their previous behavior. All modes use the same checkpoint.

- `bf16` casts the base linear layers and LoRA branches in the transformer blocks to BF16.
- `int8` stores the base weights as symmetric INT8 per output channel and keeps LoRA branches in BF16. Per-layer dequantization can make this slower than `bf16`.

Conversion runs at load time and leaves the file on disk unchanged. All modes still require a CUDA device with BF16 support. To try INT8 in the API example, set `inputs.precision` on node 8 to `"int8"`.

### Credits

Based on [VOVR-Fast by PolyU-VCLab](https://github.com/PolyU-VCLab/VOVR/tree/c4120e381cb6dd20ad48749c9ff01fef6b6e1d67) and [Meta DINOv2](https://github.com/facebookresearch/dinov2). The integration adds ComfyUI model management, SDPA and tiled reference caching. It supports the Fast release only. The paper’s optical-flow version is not included. Third-party code and weights remain subject to their respective terms.

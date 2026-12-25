"""ComfyUI V3 extension for PolyU VOVR Fast."""
from comfy_api.latest import ComfyExtension, io
from . import ops, weights

DiT = io.Custom('VOVR_DIT')
Vision = io.Custom('VOVR_VISION')
Encoder = io.Custom('VOVR_ENCODER')
Decoder = io.Custom('VOVR_DECODER')


def loader(role, node_id, title, port):
    class Loader(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            inputs = [io.Combo.Input('model_name', options=weights.choices(role))]
            if role == 'dit':
                inputs.append(io.Combo.Input(
                    'precision', options=['fp32', 'bf16', 'int8'], default='fp32', optional=True,
                    tooltip='DiT weight storage. fp32 keeps the original weights. '
                            'bf16 and int8 reduce memory use. int8 dequantizes per layer.',
                ))
            return io.Schema(node_id=node_id,display_name=title,category='VOVR/loaders',
                inputs=inputs,
                outputs=[port.Output(display_name=role)])

        @classmethod
        def execute(cls, model_name, precision='fp32'):
            return io.NodeOutput(weights.load(role, model_name, precision))
    Loader.__name__ = node_id
    Loader.__qualname__ = node_id
    return Loader


VOVRModelLoader = loader('dit','VOVRModelLoader','VOVR Load DiT',DiT)
VOVRVisionLoader = loader('vision','VOVRVisionLoader','VOVR Load DINOv2',Vision)
VOVREncoderLoader = loader('encoder','VOVREncoderLoader','VOVR Load Encoder',Encoder)
VOVRDecoderLoader = loader('decoder','VOVRDecoderLoader','VOVR Load Decoder',Decoder)


class VOVRResize(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='VOVRResize',display_name='VOVR Resize',category='VOVR',
            description='Resize all frames to the final resolution before encoding. 1 = restore only.',
            inputs=[io.Image.Input('images'),io.Int.Input('scale',default=2,min=1,max=4)],
            outputs=[io.Image.Output(display_name='images')])

    @classmethod
    def execute(cls, images, scale):
        return io.NodeOutput(ops.resize(images,scale))


class VOVREncode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='VOVREncode',display_name='VOVR VAE Encode',category='VOVR',
            inputs=[Encoder.Input('encoder'),io.Image.Input('images')],
            outputs=[io.Latent.Output(display_name='latent')])

    @classmethod
    def execute(cls, encoder, images):
        return io.NodeOutput(ops.encode(encoder,images))


class VOVRConditioning(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='VOVRConditioning',display_name='VOVR DINOv2 Conditioning',category='VOVR',
            description='Use the same resized frames as Encode. Tile sizes are in output pixels. Reduce batch size first if short on VRAM.',
            inputs=[Vision.Input('vision'),io.Image.Input('images'),
                io.Int.Input('tile_size',default=512,min=128,max=1024,step=16),
                io.Int.Input('tile_overlap',default=128,min=0,max=1008,step=16),
                io.Int.Input('batch_size',default=4,min=1,max=16)],
            outputs=[io.Conditioning.Output(display_name='conditioning')])

    @classmethod
    def execute(cls, vision, images, tile_size, tile_overlap, batch_size):
        return io.NodeOutput(ops.condition(vision,images,tile_size,tile_overlap,batch_size))


class VOVRSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='VOVRSampler',display_name='VOVR Sampler • One Step',category='VOVR',
            inputs=[DiT.Input('model'),io.Latent.Input('latent'),io.Conditioning.Input('conditioning'),
                    io.Int.Input('seed',default=0,min=0,max=0xffffffffffffffff,control_after_generate=True)],
            outputs=[io.Latent.Output(display_name='latent')])

    @classmethod
    def execute(cls, model, latent, conditioning, seed):
        return io.NodeOutput(ops.sample(model,latent,conditioning,seed))


class VOVRDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='VOVRDecode',display_name='VOVR VAE Decode',category='VOVR',
            inputs=[Decoder.Input('decoder'),io.Latent.Input('latent'),
                io.Image.Input('reference',optional=True,tooltip='LRDec requires the resized frames from Encode. FC-VAE ignores this input.'),
                io.Boolean.Input('tile_cache',default=True,optional=True,
                    tooltip='LRDec: 仅上传当前分块并缓存参考帧。关闭可对比原版；FC-VAE 不受影响。')],
            outputs=[io.Image.Output(display_name='images')])

    @classmethod
    def execute(cls, decoder, latent, reference=None, tile_cache=True):
        return io.NodeOutput(ops.decode(decoder,latent,reference,tile_cache))


class VOVRExtension(ComfyExtension):
    async def get_node_list(self):
        return [VOVRModelLoader,VOVRVisionLoader,VOVREncoderLoader,VOVRDecoderLoader,
                VOVRResize,VOVREncode,VOVRConditioning,VOVRSampler,VOVRDecode]


async def comfy_entrypoint():
    return VOVRExtension()

"""Run with ComfyUI's Python: python tests/test_precision.py /path/to/ComfyUI"""
import importlib
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.model = nn.Module()
        self.layer = quant.LoRALinear(nn.Linear(16, 12), rank=4)
        self.model.blocks = nn.ModuleList([nn.Sequential(self.layer)])
        self.model.head = nn.Linear(12, 8)
        self.model.requires_grad_(False)

    def test_legacy_loader(self):
        schema = plugin.VOVRModelLoader.INPUT_TYPES()
        self.assertNotIn('precision', schema['required'])
        self.assertEqual(schema['optional']['precision'][1]['default'], 'fp32')
        with patch.object(plugin.weights, 'load') as load:
            plugin.VOVRModelLoader.execute('model')
            load.assert_called_once_with('dit', 'model', 'fp32')

    def test_other_loaders(self):
        for cls in (plugin.VOVREncoderLoader, plugin.VOVRDecoderLoader, plugin.VOVRVisionLoader):
            for section in cls.INPUT_TYPES().values():
                self.assertNotIn('precision', section)

    def test_original_weights(self):
        original = self.layer.base.weight
        quant.set_dit_precision(self.model, 'fp32')
        self.assertIs(self.layer.base.weight, original)
        self.assertEqual(original.dtype, torch.float32)

    def test_bf16(self):
        quant.set_dit_precision(self.model, 'bf16')
        self.assertEqual(self.layer.base.weight.dtype, torch.bfloat16)
        self.assertEqual(self.model.head.weight.dtype, torch.float32)

    def test_int8_storage_and_adapters(self):
        self.layer.base.weight[0].zero_()
        original = self.layer.base.weight
        down = self.layer.lora_down.weight.bfloat16()
        self.layer.lora_up.weight.normal_()
        up = self.layer.lora_up.weight.bfloat16()
        quant.set_dit_precision(self.model, 'int8')
        base = self.layer.base
        self.assertEqual(base.qweight.dtype, torch.int8)
        self.assertFalse(base.qweight.requires_grad)
        self.assertIn('qweight', dict(base.named_parameters(recurse=False)))
        self.assertEqual(base.scale.shape, (12, 1))
        self.assertTrue((base.scale > 0).all())
        self.assertTrue((base.qweight[0] == 0).all())
        self.assertTrue(((original - base.qweight * base.scale).abs() <= base.scale * 0.5001).all())
        self.assertTrue(torch.equal(down, self.layer.lora_down.weight))
        self.assertTrue(torch.equal(up, self.layer.lora_up.weight))
        self.assertEqual(self.model.head.weight.dtype, torch.float32)

    def test_int8_forward(self):
        x = torch.randn(2, 3, 16)
        for bias in (True, False):
            base = quant.QuantLinear(nn.Linear(16, 12, bias=bias).requires_grad_(False))
            expected = F.linear(x, base.qweight * base.scale, base.bias)
            torch.testing.assert_close(base(x), expected)
            with torch.autocast('cpu', dtype=torch.bfloat16):
                y = base(x)
            self.assertEqual(y.dtype, torch.bfloat16)
            self.assertTrue(torch.isfinite(y).all())

    def test_invalid_precision(self):
        with self.assertRaises(ValueError):
            quant.set_dit_precision(self.model, 'unknown')


def setUpModule():
    global plugin, quant
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root.parent))
    try:
        plugin = importlib.import_module(root.name)
        quant = plugin.quant
    finally:
        sys.path.pop(0)


if __name__ == '__main__':
    sys.path.insert(0, str(Path(sys.argv.pop(1)).resolve()))
    from comfy.cli_args import args
    args.cpu = True
    unittest.main()

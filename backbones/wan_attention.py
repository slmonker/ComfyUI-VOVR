import torch


def attention(q, k, v):
    tensors = [t.transpose(1, 2).to(torch.bfloat16) for t in (q, k, v)]
    out = torch.nn.functional.scaled_dot_product_attention(*tensors)
    return out.transpose(1, 2).contiguous().to(q.dtype)

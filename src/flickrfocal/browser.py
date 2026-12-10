"""The copy of the focal model that runs in a web browser (scripts/22_publish_hf.py, demo/web).

BrowserModel is what gets exported to ONNX: one photo in, the 48 bin probabilities out, already averaged with the
mirror image as modeling.predict_image does. weights_to_8bit then stores the weight matrices in 8 bits, which makes
the download a quarter of the size while the arithmetic stays in 32-bit floats.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class BrowserModel(torch.nn.Module):
    """The photo and its mirror image in one batch, log-probabilities averaged (predict_image with cfg["flip"]).
    The head is written as a plain matrix product, so weights_to_8bit compresses it too."""

    def __init__(self, net):
        super().__init__()
        self.backbone = net.backbone
        self.w = torch.nn.Parameter(net.cls.weight.detach().t().contiguous())
        self.b = torch.nn.Parameter(net.cls.bias.detach().clone())

    def forward(self, x):  # (1, 3, S, S), normalised
        lp = (self.backbone(torch.cat([x, x.flip(3)], 0)) @ self.w + self.b).log_softmax(1)
        return lp.mean(0, keepdim=True).softmax(1)


def weights_to_8bit(src: Path, dst: Path) -> int:
    """Store each MatMul weight matrix of an ONNX file in 8 bits, with one scale per output column; a
    DequantizeLinear node turns it back into 32-bit floats. Returns how many matrices were converted.

    Quantising the activations as well (onnxruntime's quantize_dynamic) was faster, but moved some estimates by
    20%: this network has a few very large activations, which 8 bits can't hold together with the small ones.
    """
    import onnx
    from onnx import helper, numpy_helper

    m = onnx.load(str(src))
    g = m.graph
    inits = {i.name: i for i in g.initializer}
    nodes, done = [], set()
    for node in g.node:
        name = node.input[1] if node.op_type == "MatMul" else None
        if name in inits:
            if name not in done:
                w = numpy_helper.to_array(inits[name]).astype(np.float32)  # (in, out)
                scale = (np.maximum(np.abs(w).max(0), 1e-12) / 127).astype(np.float32)
                q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
                g.initializer.remove(inits[name])
                g.initializer.extend([numpy_helper.from_array(q, f"{name}_q"),
                                      numpy_helper.from_array(scale, f"{name}_scale"),
                                      numpy_helper.from_array(np.zeros(w.shape[1], np.int8), f"{name}_zero")])
                nodes.append(helper.make_node("DequantizeLinear", [f"{name}_q", f"{name}_scale", f"{name}_zero"],
                                              [f"{name}_float"], axis=1, name=f"{name}_dequantize"))
                done.add(name)
            node.input[1] = f"{name}_float"
        nodes.append(node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.checker.check_model(m)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(dst))
    return len(done)

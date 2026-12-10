"""The browser copy of the model (flickrfocal.browser, used by scripts/22_publish_hf.py and demo/web)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from flickrfocal.browser import BrowserModel, weights_to_8bit  # noqa: E402


class Backbone(torch.nn.Module):
    """A tiny stand-in for the ViT: patches -> tokens -> a linear layer on 3-D input (exported as MatMul)."""

    def __init__(self):
        super().__init__()
        self.patch = torch.nn.Conv2d(3, 8, 4, stride=4)
        self.mlp = torch.nn.Linear(8, 16)

    def forward(self, x):
        tokens = self.patch(x).flatten(2).transpose(1, 2)
        return torch.nn.functional.gelu(self.mlp(tokens)).mean(1)


class Tiny(torch.nn.Module):
    """Shaped like modeling.Net: .backbone and .cls, and forward returns (logits, regression output)."""

    def __init__(self):
        super().__init__()
        self.backbone, self.cls = Backbone(), torch.nn.Linear(16, 6)

    def forward(self, x):
        return self.cls(self.backbone(x)), None


@pytest.fixture
def net_and_photo():
    torch.manual_seed(0)
    return Tiny().eval(), torch.randn(1, 3, 16, 16)


def test_browser_model_averages_with_the_mirror_image(net_and_photo):
    net, x = net_and_photo
    with torch.no_grad():
        lp = (net(x)[0].log_softmax(1) + net(x.flip(3))[0].log_softmax(1)) / 2
        assert torch.allclose(BrowserModel(net)(x), lp.softmax(1), atol=1e-6)


def test_8bit_weights_keep_the_answers(net_and_photo, tmp_path):
    net, x = net_and_photo
    full, small = tmp_path / "full.onnx", tmp_path / "small.onnx"
    torch.onnx.export(BrowserModel(net).eval(), (x,), str(full), input_names=["image"], output_names=["probs"],
                      opset_version=17, dynamo=False)
    assert weights_to_8bit(full, small) == 2  # the backbone's linear layer and the head
    g = onnx.load(str(small)).graph
    assert sum(i.data_type == onnx.TensorProto.INT8 for i in g.initializer) == 4  # 2 weights + 2 zero points
    assert sum(n.op_type == "DequantizeLinear" for n in g.node) == 2

    def run(path):
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]

    p_full, p_small = run(full), run(small)
    assert p_small.shape == (1, 6) and abs(float(p_small.sum()) - 1) < 1e-5
    assert np.abs(p_full - p_small).max() < 5e-3

"""Optional CPU adapters for the exact checkpoints in Colab section 5.3."""

import hashlib
import io
import json
import zipfile

import torch
from torch import nn


class ResidualNet(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.first = nn.Linear(d, 64)
        self.block = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64)
        )
        self.head = nn.Linear(64, k)

    def forward(self, x):
        base = self.first(x)
        return self.head(base + self.block(base))


class FeatureTransformer(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(d, 32))
        self.bias = nn.Parameter(torch.empty(d, 32))
        self.cls = nn.Parameter(torch.empty(1, 1, 32))
        layer = nn.TransformerEncoderLayer(32, 4, 64, 0.15, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(32, k)

    def forward(self, x):
        t = self.scale * x.unsqueeze(-1) + self.bias
        return self.head(self.enc(torch.cat([self.cls.expand(len(x), -1, -1), t], 1))[:, 0])


def load_network(name, path, digest, inputs, outputs):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Checkpoint thí nghiệm đã thay đổi.")
    if name == "tabnet":
        from pytorch_tabnet.tab_network import TabNet

        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            params = json.loads(archive.read("model_params.json"))["init_params"]
            if (params["input_dim"], params["output_dim"]) != (inputs, outputs):
                raise ValueError("Kích thước TabNet không khớp.")
            model = TabNet(
                inputs, outputs, n_d=16, n_a=16, n_steps=3, group_attention_matrix=torch.eye(inputs)
            )
            state = torch.load(
                io.BytesIO(archive.read("network.pt")), map_location="cpu", weights_only=True
            )
    else:
        model = {"residual": ResidualNet, "ft_small": FeatureTransformer}[name](inputs, outputs)
        state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)["state"]
    model.load_state_dict(state, strict=True)
    model.eval()

    @torch.inference_mode()
    def predict_proba(x):
        logits = model(torch.from_numpy(x))
        if name == "tabnet":
            logits = logits[0]
        return torch.softmax(logits.double(), dim=1).numpy()

    return predict_proba

"""Tokenize RGB images and average the transformer outputs."""

from torch import nn

from transformer import Transformer


class PatchEncoder:
    """An invertible change of units and layout, with white at zero."""

    def __init__(self, size=48, patch=4):
        if min(size, patch) <= 0 or size % patch:
            raise ValueError("Patch size must divide the image size")
        self.side = size // patch
        self.patch = patch
        self.shape = (self.side**2, 3 * patch**2)

    def encode(self, rgb):
        s, p = self.side, self.patch
        x = (255 - rgb.float()) / 32
        return (
            x.reshape(len(x), s, p, s, p, 3)
            .transpose(2, 3)
            .reshape(len(x), *self.shape)
        )


class MeanEncoder(nn.Module):
    def __init__(self, side, inputs, outputs, width, depth, heads, kv_heads, timed):
        super().__init__()
        self.proj = nn.Linear(inputs, width, bias=False)
        assert not timed
        self.time = None
        self.backbone = Transformer(side, width, depth, heads, kv_heads)
        self.out = nn.Linear(width, outputs, bias=False)
        nn.init.normal_(self.out.weight, std=0.01)

    def forward(self, x):
        states = self.backbone(self.proj(x))
        return self.out(states.float().mean(dim=1, keepdim=True)).float()

import torch
import torch.nn as nn


class LayerNorm2d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2)


class Mlp2d(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.dwconv = nn.Conv2d(
            hidden_dim,
            hidden_dim,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_dim,
        )
        self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dwconv(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


class SimpleSSM(nn.Module):
    """
    Lightweight sequence mixer used to approximate the role of a 2D Mamba block
    without relying on extra third-party kernels.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.expand = expand
        d_inner = max(1, int(expand * d_model))
        self.d_inner = d_inner

        self.in_proj = nn.Linear(d_model, d_inner)
        self.dwconv = nn.Conv1d(
            d_inner,
            d_inner,
            kernel_size=d_conv,
            padding=d_conv // 2,
            groups=d_inner,
        )
        self.x_proj = nn.Linear(d_inner, d_state * 2)
        self.A = nn.Parameter(torch.randn(d_inner, d_state) * 0.02)
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model)

    def forward(self, x):
        # x: [B, L, C]
        x = self.in_proj(x)
        y = x.transpose(1, 2)
        y = self.dwconv(y)[..., : x.shape[1]]
        y = y.transpose(1, 2)

        delta, gate = self.x_proj(y).chunk(2, dim=-1)
        state = torch.einsum("blc,cd->bld", y, self.A)
        state = torch.tanh(state + delta)
        gate = torch.sigmoid(gate)
        mixed = torch.einsum("bld,dc->blc", gate * state, self.A.transpose(0, 1))
        y = y + mixed * self.D
        return self.out_proj(y)


class SS2DSimple(nn.Module):
    """
    Apply the lightweight sequence mixer along multiple scan directions and
    merge the results back into a 2D feature map.
    """

    def __init__(self, d_model, d_state=16, expand=2, scan_directions=4):
        super().__init__()
        if scan_directions not in (2, 4):
            raise ValueError(
                "scan_directions must be 2 or 4, got {}".format(scan_directions)
            )
        self.scan_directions = scan_directions
        self.ssm = SimpleSSM(d_model, d_state=d_state, expand=expand)
        self.merge = nn.Conv2d(d_model * scan_directions, d_model, kernel_size=1)

    def _scan(self, x, transpose=False, reverse=False):
        if transpose:
            x = x.transpose(-2, -1)

        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)
        if reverse:
            seq = torch.flip(seq, dims=[1])

        seq = self.ssm(seq)

        if reverse:
            seq = torch.flip(seq, dims=[1])

        y = seq.transpose(1, 2).reshape(b, c, h, w)
        if transpose:
            y = y.transpose(-2, -1)
        return y

    def forward(self, x):
        outs = [
            self._scan(x, transpose=False, reverse=False),
            self._scan(x, transpose=False, reverse=True),
        ]
        if self.scan_directions == 4:
            outs.extend(
                [
                    self._scan(x, transpose=True, reverse=False),
                    self._scan(x, transpose=True, reverse=True),
                ]
            )
        return self.merge(torch.cat(outs, dim=1))


class MambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, expand=2, mlp_ratio=4.0, drop_path=0.0, scan_directions=4):
        super().__init__()
        del drop_path
        self.norm1 = LayerNorm2d(dim)
        self.ss2d = SS2DSimple(
            dim,
            d_state=d_state,
            expand=expand,
            scan_directions=scan_directions,
        )
        self.norm2 = LayerNorm2d(dim)
        mlp_hidden = max(1, int(dim * mlp_ratio))
        self.mlp = Mlp2d(dim, mlp_hidden)

    def forward(self, x):
        x = x + self.ss2d(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

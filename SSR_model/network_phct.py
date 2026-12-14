
import time

import torch
import torch.nn as nn

from SSR_model.common import generate_pattern, Modulation
from SSR_model.base_phct import RLFB, ESA, TransformerBlock, WithBias_LayerNorm

try:
    from SSR_model.mamba_modules import MambaBlock

    MAMBA_AVAILABLE = True
except ImportError:
    MambaBlock = None
    MAMBA_AVAILABLE = False


class ParallelETMambaBlock(nn.Module):
    """
    ET and Mamba process the same features in parallel, then fuse by 1x1 conv.
    """

    def __init__(
        self,
        n_feats,
        mamba_d_state=16,
        mamba_expand=2,
        mamba_mlp_ratio=4.0,
        mamba_scan_directions=4,
        transformer_num_heads=8,
    ):
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise ImportError("Mamba modules are not available.")
        if n_feats % int(transformer_num_heads) != 0:
            raise ValueError(
                "n_feats={} must be divisible by transformer_num_heads={}".format(
                    n_feats, transformer_num_heads
                )
            )

        self.et_branch = TransformerBlock(
            n_feats, int(transformer_num_heads), 2.66, False, WithBias_LayerNorm
        )
        self.mamba_branch = MambaBlock(
            dim=n_feats,
            d_state=mamba_d_state,
            expand=mamba_expand,
            mlp_ratio=mamba_mlp_ratio,
            scan_directions=mamba_scan_directions,
        )
        self.fusion = nn.Conv2d(
            n_feats * 2, n_feats, kernel_size=1, stride=1, padding=0, bias=True
        )

    def forward(self, x):
        et_feat = self.et_branch(x)
        mamba_feat = self.mamba_branch(x)
        return self.fusion(torch.cat([et_feat, mamba_feat], dim=1))


class MakeGroup(nn.Module):
    def __init__(self, n_feats, group='conv3', mamba_cfg=None):
        super(MakeGroup, self).__init__()
        mamba_cfg = {} if mamba_cfg is None else mamba_cfg
        mamba_d_state = int(mamba_cfg.get('mamba_d_state', 16))
        mamba_expand = int(mamba_cfg.get('mamba_expand', 2))
        mamba_mlp_ratio = float(mamba_cfg.get('mamba_mlp_ratio', 4.0))
        mamba_scan_directions = int(mamba_cfg.get('mamba_scan_directions', 4))
        transformer_num_heads = int(mamba_cfg.get('transformer_num_heads', 8))

        block_list = []
        for s in group.lower().split('+'):
            num = int(s[:s.find('*')]) if s.find('*') >= 0 else 1
            if num >= 1:
                ss = s[s.find('*') + 1 :]

                if ss == 'conv1':
                    assert num == 1
                    block_list.append(
                        nn.Conv2d(
                            n_feats,
                            n_feats,
                            kernel_size=(1, 1),
                            stride=(1, 1),
                            padding=(0, 0),
                        )
                    )

                elif ss == 'conv3':
                    assert num == 1
                    block_list.append(
                        nn.Conv2d(
                            n_feats,
                            n_feats,
                            kernel_size=(3, 3),
                            stride=(1, 1),
                            padding=(1, 1),
                        )
                    )

                elif ss == 'esa':
                    block_list += [ESA(n_feats) for _ in range(num)]

                elif ss == 'rlfb':
                    block_list += [RLFB(n_feats) for _ in range(num)]

                elif ss == 'et':
                    if n_feats % transformer_num_heads != 0:
                        raise ValueError(
                            "n_feats={} must be divisible by transformer_num_heads={}".format(
                                n_feats, transformer_num_heads
                            )
                        )
                    block_list += [
                        TransformerBlock(
                            n_feats,
                            transformer_num_heads,
                            2.66,
                            False,
                            WithBias_LayerNorm,
                        )
                        for _ in range(num)
                    ]

                elif ss in (
                    'etmamba',
                    'etmambaparallel',
                    'et_mamba_parallel',
                    'parallel_et_mamba',
                ):
                    block_list += [
                        ParallelETMambaBlock(
                            n_feats,
                            mamba_d_state=mamba_d_state,
                            mamba_expand=mamba_expand,
                            mamba_mlp_ratio=mamba_mlp_ratio,
                            mamba_scan_directions=mamba_scan_directions,
                            transformer_num_heads=transformer_num_heads,
                        )
                        for _ in range(num)
                    ]

                elif ss == 'mamba':
                    if not MAMBA_AVAILABLE:
                        raise ImportError("Mamba modules are not available.")
                    block_list += [
                        MambaBlock(
                            dim=n_feats,
                            d_state=mamba_d_state,
                            expand=mamba_expand,
                            mlp_ratio=mamba_mlp_ratio,
                            scan_directions=mamba_scan_directions,
                        )
                        for _ in range(num)
                    ]

                else:
                    print(ss)
                    raise NotImplementedError

        self.body = nn.Sequential(*block_list)

    def forward(self, x):
        x = self.body(x)
        return x


class PHCT(nn.Module):

    def __init__(self, in_nc, out_nc, para1, para2, para3, para4, scale=2, para5=None):
        super(PHCT, self).__init__()

        before_modulation_attention = para1
        after_modulation_attention = para2

        self.modulation = para3
        if not para3:
            print('ablation mode - not using modulation')
            time.sleep(2)

        n_feats = para4 if para4 is not None else 48

        self.head = nn.Conv2d(in_nc, n_feats, (3, 3), (1, 1), (1, 1), bias=True)

        self.body1 = MakeGroup(n_feats, before_modulation_attention, mamba_cfg=para5)
        if self.modulation:
            self.att = Modulation(n_feats, nc=in_nc, scale=2)
        self.body2 = MakeGroup(n_feats, after_modulation_attention, mamba_cfg=para5)

        if scale == 1:
            modules_tail = [
                nn.Conv2d(n_feats, n_feats, (3, 3), (1, 1), (1, 1), bias=True),
                nn.Conv2d(n_feats, out_nc, (3, 3), (1, 1), (1, 1), bias=True),
            ]
        elif scale == 2:
            modules_tail = [
                nn.Conv2d(n_feats, n_feats * 4, (3, 3), (1, 1), (1, 1), bias=True),
                nn.PixelShuffle(2),
                nn.Conv2d(n_feats, out_nc, (3, 3), (1, 1), (1, 1), bias=True),
            ]
        else:
            raise NotImplementedError
        self.tail = nn.Sequential(*modules_tail)

    def forward(self, x, para, json):
        if self.modulation:
            psim = generate_pattern(x, para, json, modamp=0.5, pattern_size='sim')

        x = self.head(x)

        res = self.body1(x)
        if self.modulation:
            res = self.att(res, psim)
        res = self.body2(res)
        res += x

        res = self.tail(res)
        return res

    def forward_with_pattern(self, x, praw=None, psim=None):
        del praw
        x = self.head(x)

        res = self.body1(x)
        if self.modulation:
            res = self.att(res, psim)
        res = self.body2(res)
        res += x

        res = self.tail(res)
        return res


if __name__ == '__main__':
    from thop import profile

    device = torch.device('cuda:0')
    torch.backends.cudnn.benchmark = True

    model = PHCT(9, 1, 'Conv3', 'RLFB+ET+Mamba+Conv3', True, 48, scale=2, para5={
        'mamba_d_state': 8,
        'mamba_expand': 1,
        'mamba_mlp_ratio': 1.5,
        'mamba_scan_directions': 2,
        'transformer_num_heads': 8,
    })
    model = model.to(device)
    model.eval()

    for _, v in model.named_parameters():
        v.requires_grad = False

    a = torch.randn((1, 9, 256, 256), dtype=torch.float32, device=device)
    psim = torch.randn((1, 9, 512, 512), dtype=torch.float32, device=device)

    class Wrap(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, p):
            return self.m.forward_with_pattern(x, psim=p)

    flops, params = profile(Wrap(model), inputs=(a, psim), verbose=False)
    print("params: {} M, GFlops: {}".format(params / 10 ** 6, 2 * flops / 10 ** 9))

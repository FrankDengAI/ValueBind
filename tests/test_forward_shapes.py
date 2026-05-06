import torch

from valuebind.fusion.cmrf import CMRFConfig, CrossModalReasoningFusion
from valuebind.fusion.uvrs_projection import UVRSProjection, UVRSProjectionConfig


def test_uvrs_then_cmrf_shape():
    B, d = 3, 256
    uvrs = UVRSProjection(UVRSProjectionConfig(embedding_dim=d, mlp_hidden_dim=128))
    zv = torch.randn(B, d)
    zt = torch.randn(B, d)
    zn = torch.randn(B, d)
    emb, _factors = uvrs(visual_features=zv, textual_features=zt, numeric_features=zn)
    assert emb["visual"].shape == (B, d)

    cmrf = CrossModalReasoningFusion(CMRFConfig(), embedding_dim=d)
    fused, conf, conflict = cmrf(emb)
    assert fused.shape == (B, d)
    assert set(conf.keys()) == {"visual", "textual", "numeric"}

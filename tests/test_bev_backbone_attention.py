"""Integration tests for parameter-free attention wired into BaseBEVBackbone.

These exercise the actual call site edit in
``pcdet/models/backbones_2d/base_bev_backbone.py`` (the ``ATTENTION`` config
hook), not just the standalone attention module, to prove the wiring works
end-to-end. They are skipped automatically when torch / a built pcdet is not
installed.
"""

import pytest

torch = pytest.importorskip("torch")
# Import the EXISTING (non-new) call-site module; skip if pcdet isn't built.
bev = pytest.importorskip("pcdet.models.backbones_2d.base_bev_backbone")
pfa = pytest.importorskip("pcdet.models.backbones_2d.parameter_free_attention")

BaseBEVBackbone = bev.BaseBEVBackbone


class Cfg(dict):
    """Minimal stand-in for the EasyDict model config used by the backbone."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _base_cfg(**extra):
    cfg = Cfg(
        LAYER_NUMS=[1, 1],
        LAYER_STRIDES=[1, 2],
        NUM_FILTERS=[16, 32],
        UPSAMPLE_STRIDES=[1, 2],
        NUM_UPSAMPLE_FILTERS=[32, 32],
    )
    cfg.update(extra)
    return cfg


def _run(model):
    data_dict = {'spatial_features': torch.randn(2, 8, 32, 32)}
    return model(data_dict)['spatial_features_2d']


def test_attention_disabled_by_default():
    model = BaseBEVBackbone(_base_cfg(), input_channels=8)
    assert model.attention_blocks is None
    out = _run(model)
    assert out.shape[0] == 2 and out.shape[1] == model.num_bev_features


@pytest.mark.parametrize("mode", list(pfa.ATTENTION_MODES))
def test_attention_enabled_builds_one_block_per_level(mode):
    model = BaseBEVBackbone(_base_cfg(ATTENTION=mode), input_channels=8)
    assert model.attention_blocks is not None
    assert len(model.attention_blocks) == 2
    assert all(isinstance(m, pfa.ParameterFreeAttention) for m in model.attention_blocks)


def test_attention_adds_no_parameters():
    """Core paper claim: the attention is genuinely parameter-free."""
    baseline = BaseBEVBackbone(_base_cfg(), input_channels=8)
    attended = BaseBEVBackbone(_base_cfg(ATTENTION='pfcasa'), input_channels=8)
    n_base = sum(p.numel() for p in baseline.parameters())
    n_att = sum(p.numel() for p in attended.parameters())
    assert n_att == n_base
    # And the attention sub-modules own zero parameters.
    assert sum(p.numel() for p in attended.attention_blocks.parameters()) == 0


def test_attention_changes_output_and_preserves_shape():
    torch.manual_seed(0)
    baseline = BaseBEVBackbone(_base_cfg(), input_channels=8)
    attended = BaseBEVBackbone(_base_cfg(ATTENTION='simam'), input_channels=8)
    # Share conv weights so the only difference is the attention re-weighting.
    attended.load_state_dict(baseline.state_dict())

    data_dict = {'spatial_features': torch.randn(2, 8, 32, 32)}
    out_base = baseline({k: v.clone() for k, v in data_dict.items()})['spatial_features_2d']
    out_att = attended({k: v.clone() for k, v in data_dict.items()})['spatial_features_2d']

    assert out_base.shape == out_att.shape
    assert torch.isfinite(out_att).all()
    assert not torch.allclose(out_base, out_att)

import pytest
import torch

from compress.compression.group_allocation import allocate_groups
from compress.compression.group_calibration import candidate_table
from compress.compression.group_model import calibrate_model, linear_modules, pack_groupwise_model
from compress.compression.groupwise import GroupwiseLinear


def test_calibrate_and_pack_model_preserves_original_and_matches_dense_oracle():
    torch.manual_seed(77)
    model = torch.nn.Sequential(
        torch.nn.Linear(7, 5), torch.nn.Tanh(), torch.nn.Linear(5, 2)
    ).double()
    model[2].eval()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    x = torch.randn(19, 7, dtype=torch.float64)
    profiles = calibrate_model(model, [x[:7], x[7:]], group_size=4)
    assert model.training and not model[2].training
    assert profiles["0"].count == profiles["2"].count == 19
    plans = {}
    for name in profiles:
        layer = model.get_submodule(name)
        table = candidate_table(layer, profiles[name])
        fixed = 8 + layer.bias.numel() * layer.bias.element_size()
        budget = fixed + sum(
            next(x["bytes"] for x in group["options"] if x["bits"] == 4) for group in table
        )
        plans[name] = allocate_groups(table, budget, fixed_bytes=fixed)
    packed = pack_groupwise_model(model, plans, group_size=4)
    assert isinstance(packed[0], GroupwiseLinear) and isinstance(packed[2], GroupwiseLinear)
    hidden = torch.nn.functional.linear(x, packed[0].dequantize_weight(), packed[0].bias).tanh()
    expected = torch.nn.functional.linear(hidden, packed[2].dequantize_weight(), packed[2].bias)
    torch.testing.assert_close(packed(x), expected)
    for name, value in before.items():
        assert torch.equal(value, model.state_dict()[name])
    assert not any(module._forward_pre_hooks for module in model.modules())


def test_shared_and_failed_calibration_cleanup():
    layer = torch.nn.Linear(3, 3)
    with pytest.raises(ValueError):
        linear_modules(torch.nn.Sequential(layer, layer))
    model = torch.nn.Sequential(torch.nn.Linear(3, 2))
    with pytest.raises(ValueError):
        calibrate_model(model, [torch.ones(2, 4)], group_size=2)
    assert model.training and not model[0]._forward_pre_hooks
    with pytest.raises(ValueError):
        pack_groupwise_model(model, {"missing": None})

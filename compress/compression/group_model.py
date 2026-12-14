"""Explicit model adapters for ordinary, independently owned linear modules."""

import copy
from collections import Counter

import torch
from torch import nn

from .group_allocation import GroupPlan
from .group_calibration import GroupCalibration
from .groupwise import GroupwiseLinear


def linear_modules(model, names=None):
    modules = dict(model.named_modules())
    names = (
        [name for name, module in modules.items() if type(module) is nn.Linear]
        if names is None
        else list(names)
    )
    if not names or len(set(names)) != len(names):
        raise ValueError("select a nonempty set of distinct linear module names")
    all_modules = list(model.named_modules(remove_duplicate=False))
    aliases = Counter(id(module) for _, module in all_modules)
    parameters = list(model.named_parameters(remove_duplicate=False))
    identities = Counter(id(parameter) for _, parameter in parameters)
    storages = Counter(parameter.untyped_storage().data_ptr() for _, parameter in parameters)
    if any(isinstance(module, nn.MultiheadAttention) for module in modules.values()):
        raise ValueError("MultiheadAttention reads child weights directly and requires an adapter")
    selected = {}
    for name in names:
        module = modules.get(name)
        if type(module) is not nn.Linear or aliases[id(module)] != 1:
            raise ValueError(f"expected an ordinary, unaliased linear module: {name}")
        for parameter in module.parameters():
            if (
                identities[id(parameter)] != 1
                or storages[parameter.untyped_storage().data_ptr()] != 1
            ):
                raise ValueError(f"tied/shared linear parameter requires an adapter: {name}")
        selected[name] = module
    return selected


def calibrate_model(model, inputs, *, group_size=128, names=None):
    """Observe linear inputs from model(batch), preserving model state and hooks."""
    modules = linear_modules(model, names)
    profiles = {
        name: GroupCalibration(module.in_features, group_size) for name, module in modules.items()
    }
    flags = [(module, module.training) for module in model.modules()]
    handles = []
    try:
        for name, module in modules.items():

            def observe(_module, args, kwargs, name=name):
                value = args[0] if args else kwargs.get("input")
                profiles[name].update(value)

            handles.append(module.register_forward_pre_hook(observe, with_kwargs=True))
        model.eval()
        with torch.inference_mode():
            for batch in inputs:
                model(batch)
        if any(profile.count == 0 for profile in profiles.values()):
            raise ValueError("every selected linear must execute on calibration inputs")
    finally:
        for handle in handles:
            handle.remove()
        for module, flag in flags:
            module.training = flag
    return profiles


def pack_groupwise_model(model, plans, *, group_size=128):
    """Validate all selected replacements, then return an independent model copy.

    Unselected parameters remain floating point and are outside each layer's
    budget. Models that read child .weight directly require a separate adapter.
    """
    if not isinstance(plans, dict):
        raise ValueError("plans must map exact module paths to GroupPlan objects")
    modules = linear_modules(model, plans)
    replacements = {}
    for name, module in modules.items():
        plan = plans[name]
        if not isinstance(plan, GroupPlan):
            raise ValueError("each layer requires a GroupPlan")
        replacement = GroupwiseLinear(module, group_size, plan.bits, clips=plan.clips)
        if replacement.tensor_bytes() != plan.tensor_bytes or plan.tensor_bytes > plan.budget_bytes:
            raise ValueError("plan storage does not match the realized layer")
        replacements[name] = replacement
    if "" in replacements:
        return replacements[""]
    result = copy.deepcopy(model)
    for name, replacement in replacements.items():
        parent, _, leaf = name.rpartition(".")
        setattr(result.get_submodule(parent) if parent else result, leaf, replacement)
    return result

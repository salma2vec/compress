"""Calibration-only second moments and isolated group output distortion."""
import hashlib
import torch
from .bitpack import unpack_codes
from .groupwise import group_layout, group_storage_bytes, quantize_group


class GroupCalibration:
    def __init__(self, in_features, group_size):
        self.layout = group_layout(1, in_features, group_size)
        self.in_features, self.group_size = in_features, group_size
        self.sums = [torch.zeros(end - start, end - start, dtype=torch.float64)
                     for _, start, end in self.layout]
        self.count = 0
        self._digest = hashlib.sha256()

    def update(self, inputs):
        if (not isinstance(inputs, torch.Tensor) or inputs.device.type != 'cpu' or inputs.ndim < 1
                or inputs.shape[-1] != self.in_features or not inputs.is_floating_point()
                or not bool(torch.isfinite(inputs).all())):
            raise ValueError('calibration inputs must be finite CPU floating tensors with matching width')
        rows = inputs.detach().reshape(-1, self.in_features).double()
        if rows.shape[0] < 1:
            raise ValueError('calibration batch is empty')
        # Hash canonical float64 rows in sample order, independent of batching.
        self._digest.update(rows.contiguous().numpy().tobytes())
        for index, (_, start, end) in enumerate(self.layout):
            for block in rows[:, start:end].split(4096):
                self.sums[index] += block.T @ block
        self.count += rows.shape[0]
        return self

    def moment(self, group):
        if not self.count:
            raise ValueError('calibration has no observations')
        return self.sums[group] / self.count

    def provenance(self):
        return {'samples': self.count, 'in_features': self.in_features,
                'group_size': self.group_size, 'sha256': self._digest.hexdigest(),
                'objective': 'sum of isolated group E[(X_group * weight_error)^2]; cross-group terms excluded'}


def candidate_table(linear, calibration, *, widths=(2, 4, 8)):
    if linear.in_features != calibration.in_features:
        raise ValueError('linear and calibration widths differ')
    if not widths or len(set(widths)) != len(widths):
        raise ValueError('candidate widths must be nonempty and unique')
    rows = []
    groups_per_row = len(calibration.layout)
    for index, (row, start, end) in enumerate(group_layout(linear.out_features, linear.in_features, calibration.group_size)):
        weight = linear.weight[row, start:end].detach().double()
        moment = calibration.moment(index % groups_per_row)
        options = []
        for width in sorted(widths):
            payload, scale = quantize_group(weight, width)
            restored = (unpack_codes(payload, width, end - start) - ((1 << (width - 1)) - 1)).double() * scale.double()
            delta = restored - weight
            error = float(delta @ moment @ delta)
            options.append({'bits': width, 'bytes': group_storage_bytes(end - start, width),
                            'error': max(error, 0.), 'clip': 1.})
        rows.append({'group': index, 'row': row, 'start': start, 'end': end, 'options': options})
    return rows

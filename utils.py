"""HTGS/utils.py"""

import torch

from Datasets.utils import View


def compute_discard_mask(view: View, discard_below: float, to_chw: bool) -> torch.Tensor:
    """Returns a mask that is True for the pixels below the given horizon, i.e., the ones whose normalized
    world space ray direction has a y component (pointing down) larger than discard_below."""
    local_directions = view.camera.compute_local_ray_directions()
    # the world space y component is the dot product with the second row of the camera-to-world rotation
    direction_y = local_directions.matmul(view.rotation[1]).div_(torch.linalg.norm(local_directions, dim=-1))
    mask = direction_y > discard_below
    return mask.view(1, view.camera.height, view.camera.width) if to_chw else mask.view(view.camera.height, view.camera.width, 1)

from abc import ABC, abstractmethod
from dataclasses import dataclass
from math import ceil, floor, sqrt
from typing import Generic, TypeVar, Union

import torch
from jaxtyping import Float, UInt8
from numpy import ndarray

from src.misc.image_io import prep_videos
from src.type_extensions import Modality
from src.visualization.color_map import apply_color_map_to_image
from src.visualization.layout import hcat, vcat
from torch import Tensor


@dataclass
class VisualizerCfg:
    # If true, visualizes comparison (pred, gt, [error]) as one row video
    # otherwise, visualizes them as separate videos
    vis_comp_as_row: bool = True
    comp_grid_gap: int = 2
    vis_error: bool = False
    error_color_map: str = "jet"


T = TypeVar("T", bound=VisualizerCfg)


class Visualizer(Generic[T], ABC):
    def __init__(self, cfg: T) -> None:
        super(Visualizer, self).__init__()
        self.cfg = cfg

    @property
    @abstractmethod
    def modality(self) -> Modality:
        pass

    def get_error(
        self,
        pred: Float[Tensor, "*batch channel height width"],
        gt: Float[Tensor, "*batch channel height width"],
    ) -> Float[Tensor, "*batch 3 height width"]:
        error = torch.linalg.norm(pred - gt, dim=-3)
        # Normalize across entire batch for comparisons across samples
        error -= error.min()
        error /= error.max()
        error = apply_color_map_to_image(error, self.cfg.error_color_map)
        return error

    @staticmethod
    def create_grid(
        images: Float[Tensor, "*_ channel height width"],
        dim: int,
        num_cols: int | None = None,
        gap: int = 8,
        gap_color: float | int = 1,
    ) -> Float[Tensor, "*_ channel vis_height vis_width"]:
        """Eliminates the specified dimension by creating a grid of images."""
        num_elem = images.shape[dim]
        num_cols = num_cols if num_cols is not None else floor(sqrt(num_elem))
        num_rows = ceil(num_elem / num_cols)
        num_padding = num_rows * num_cols - num_elem
        elems = list(images.unbind(dim=dim))
        if num_padding > 0:
            padding = torch.full_like(elems[0], fill_value=gap_color)
            elems = elems + [padding] * num_padding

        grid = vcat(
            *[
                hcat(*elems[i : i + num_cols], gap=gap)
                for i in range(0, len(elems), num_cols)
            ],
            gap=gap,
        )
        return grid

    def visualize(
        self,
        pred: Float[Tensor, "*batch frame channel height width"],
        gt: Float[Tensor, "*batch frame channel height width"] | None = None,
    ) -> Union[
        UInt8[ndarray, "*batch vis_frame 3 vis_height vis_width"],
        dict[str, UInt8[ndarray, "*batch vis_frame 3 vis_height vis_width"]],
    ]:
        view = self._visualize(pred, gt)
        if isinstance(view, dict):
            return {k: prep_videos(v) for k, v in view.items()}
        return prep_videos(view)

    @abstractmethod
    def _visualize(
        self,
        pred: Float[Tensor, "*batch frame channel height width"],
        gt: Float[Tensor, "*batch frame channel height width"] | None = None,
    ) -> Union[
        Float[Tensor, "*batch vis_frame 3 vis_height vis_width"],
        dict[str, Float[Tensor, "*batch vis_frame 3 vis_height vis_width"]],
    ]:
        pass

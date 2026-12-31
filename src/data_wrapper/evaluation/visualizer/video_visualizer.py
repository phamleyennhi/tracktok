from dataclasses import dataclass
from typing import OrderedDict, Union

from jaxtyping import Float, UInt8
from numpy import ndarray

from src.visualization.layout import hcat
from src.misc.image_io import prep_videos
from torch import Tensor
from einops import rearrange
from . import register_visualizer, Visualizer, VisualizerCfg


@dataclass
class VideoVisualizerCfg(VisualizerCfg):
    pass


@register_visualizer("video", VideoVisualizerCfg)
class VideoVisualizer(Visualizer[VideoVisualizerCfg]):
    modality = "video"

    @staticmethod
    def _to_bfchw(x: Tensor) -> Tensor:
        """Convert [B,C,F,H,W] → [B,F,C,H,W] if needed."""
        if x.ndim == 5 and x.shape[1] == 3 and x.shape[2] > 3:
            return rearrange(x, "b c f h w -> b f c h w")
        return x

    def visualize(
        self,
        pred: Tensor,
        gt: Tensor | None = None,
    ) -> Union[
        UInt8[ndarray, "*batch vis_frame 3 vis_height vis_width"],
        dict[str, UInt8[ndarray, "*batch vis_frame 3 vis_height vis_width"]],
    ]:
        pred = self._to_bfchw(pred)
        if gt is not None:
            gt = self._to_bfchw(gt)
        view = self._visualize(pred, gt)
        if isinstance(view, dict):
            return {k: prep_videos(v) for k, v in view.items()}
        return prep_videos(view)

    def _visualize(
        self,
        pred: Float[Tensor, "*batch frame channel height width"],
        gt: Float[Tensor, "*batch frame channel height width"] | None = None,
    ) -> Union[
        Float[Tensor, "*batch frame 3 vis_height vis_width"],
        dict[str, Float[Tensor, "*batch frame 3 vis_height vis_width"]],
    ]:
        """Expects input in [B,F,C,H,W] format, RGB in [0, 1] range."""

        videos = OrderedDict(pred=pred)
        if gt is not None:
            videos["gt"] = gt
            if self.cfg.vis_error:
                videos["error"] = self.get_error(pred, gt)
        if len(videos) == 1:
            return videos.popitem()[1]
        elif self.cfg.vis_comp_as_row:
            return hcat(*videos.values(), gap=self.cfg.comp_grid_gap)
        return videos

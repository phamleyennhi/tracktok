from src.registry import Registry

from .visualizer import Visualizer, VisualizerCfg


_visualizer_registry = Registry(Visualizer, VisualizerCfg)


def get_visualizer(
    cfg: VisualizerCfg,
) -> Visualizer:
    return _visualizer_registry.build(cfg)


get_visualizer_class = _visualizer_registry.get
register_visualizer = _visualizer_registry.register

from .video_visualizer import VideoVisualizer, VideoVisualizerCfg  # noqa F401

__all__ = [
    "Visualizer",
    "VisualizerCfg",
    "VideoVisualizer",
    "VideoVisualizerCfg",
    "get_visualizer",
    "get_visualizer_class",
    "register_visualizer",
]

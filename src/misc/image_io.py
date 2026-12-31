import io
from pathlib import Path
from typing import Any, Union

import av
import numpy as np
import torch
import torchvision.transforms as tf
from einops import rearrange, repeat
from jaxtyping import Float, UInt8
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor


def fig_to_image(
    fig: Figure,
    dpi: int = 100,
    device: torch.device = torch.device("cpu"),
) -> Float[Tensor, "3 height width"]:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="raw", dpi=dpi)
    buffer.seek(0)
    data = np.frombuffer(buffer.getvalue(), dtype=np.uint8)
    h = int(fig.bbox.bounds[3])
    w = int(fig.bbox.bounds[2])
    data = rearrange(data, "(h w c) -> c h w", h=h, w=w, c=4)
    buffer.close()
    return (torch.tensor(data, device=device, dtype=torch.float32) / 255)[:3]


def norm_images(
    tensor: Float[Tensor, "*batch channel height width"],
    value_range: tuple[float | int, float | int] | None = (-1, 1),
    scale_each: bool = False,
) -> Float[Tensor, "*batch channel height width"]:
    tensor = tensor.clone()  # avoid modifying tensor in-place
    if value_range is not None and not isinstance(value_range, tuple):
        raise TypeError(
            "value_range has to be a tuple (min, max) if specified. min and max are numbers"
        )

    def norm_ip(img: Tensor, low, high):
        img.clamp_(min=low, max=high)
        img.sub_(low).div_(max(high - low, 1e-5))

    if value_range is not None:
        norm_ip(tensor, value_range[0], value_range[1])
    elif scale_each:
        norm_ip(
            tensor,
            tensor.amin(dim=(-1, -2, -3), keepdim=True),
            tensor.amax(dim=(-1, -2, -3), keepdim=True),
        )
    else:
        norm_ip(tensor, tensor.min(), tensor.max())
    return tensor


def prep_images(
    tensor: Float[Tensor, "*batch channel height width"],
    normalize: bool = False,
    value_range: tuple[float | int, float | int] | None = (-1, 1),
    scale_each: bool = False,
    channel_last: bool = True,
) -> Union[
    UInt8[np.ndarray, "*batch height width 3"],
    UInt8[np.ndarray, "*batch height width 4"],
    UInt8[np.ndarray, "*batch 3 height width"],
    UInt8[np.ndarray, "*batch 4 height width"],
]:
    # Ensure that there are 3 or 4 channels.
    *_, channel, _, _ = tensor.shape
    if channel == 1:
        tensor = repeat(tensor, "... () h w -> ... c h w", c=3)
    assert tensor.shape[-3] in (3, 4)

    if normalize:
        tensor = norm_images(tensor, value_range=value_range, scale_each=scale_each)

    tensor = (tensor.detach().clip(min=0, max=1) * 255).to(
        dtype=torch.uint8, device="cpu"
    )
    if channel_last:
        tensor = rearrange(tensor, "... c h w -> ... h w c")
    return tensor.numpy()


def prep_videos(
    tensor: Float[Tensor, "*batch frame 3 height width"],
    normalize: bool = False,
    value_range: tuple[float | int, float | int] | None = (-1, 1),
    scale_each: bool = False,
) -> UInt8[np.ndarray, "*batch frame 3 height width"]:
    return prep_images(
        tensor,
        normalize=normalize,
        value_range=value_range,
        scale_each=scale_each,
        channel_last=False,
    )


def save_image(
    image: UInt8[np.ndarray, "height width channel"],
    path: Union[Path, str],
) -> None:
    """Save an image. Assumed to be in range 0-1."""
    # Create the parent directory if it doesn't already exist.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    # Save the image.
    Image.fromarray(image).save(path)


def load_image(
    path: Union[Path, str],
) -> Float[Tensor, "3 height width"]:
    return tf.ToTensor()(Image.open(path))[:3]


# TODO replace this once VideoEncoder in torchcodec
def write_video(
    filename: str,
    video_array: Tensor | np.ndarray,  # [T, H, W, C], dtype=uint8
    fps: float,
    video_codec: str = "libx264",
    options: dict[str, Any] | None = None,
    audio_array: Tensor | None = None,  # [C, N]
    audio_fps: float | None = None,
    audio_codec: str | None = None,
    audio_options: dict[str, Any] | None = None,
) -> None:
    # Round FPS for PyAV compatibility
    if isinstance(fps, float):
        fps = int(np.round(fps))

    video_array = torch.as_tensor(video_array, dtype=torch.uint8).numpy(force=True)

    with av.open(filename, mode="w") as container:
        stream = container.add_stream(video_codec, rate=fps)
        stream.width = video_array.shape[2]
        stream.height = video_array.shape[1]
        stream.pix_fmt = "yuv420p" if video_codec != "libx264rgb" else "rgb24"
        stream.options = options or {}

        if audio_array is not None:
            a_stream = container.add_stream(audio_codec, rate=audio_fps)
            a_stream.options = audio_options or {}

            audio_format_dtypes = {
                "dbl": "<f8",
                "dblp": "<f8",
                "flt": "<f4",
                "fltp": "<f4",
                "s16": "<i2",
                "s16p": "<i2",
                "s32": "<i4",
                "s32p": "<i4",
                "u8": "u1",
                "u8p": "u1",
            }

            num_channels = audio_array.shape[0]
            audio_layout = "stereo" if num_channels > 1 else "mono"
            audio_sample_fmt = container.streams.audio[0].format.name
            dtype = np.dtype(audio_format_dtypes[audio_sample_fmt])

            audio_array = torch.as_tensor(audio_array).numpy(force=True).astype(dtype)

            frame = av.AudioFrame.from_ndarray(
                audio_array, format=audio_sample_fmt, layout=audio_layout
            )
            frame.sample_rate = audio_fps

            for packet in a_stream.encode(frame):
                container.mux(packet)

            for packet in a_stream.encode():
                container.mux(packet)

        for img in video_array:
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            try:
                frame.pict_type = "NONE"
            except TypeError:
                from av.video.frame import PictureType

                frame.pict_type = PictureType.NONE

            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)


def save_video(
    video: UInt8[np.ndarray, "frame 3 height width"], path: Union[Path, str], **kwargs
) -> None:
    """Save an image. Assumed to be in range 0-1."""
    # Create the parent directory if it doesn't already exist.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    # Save the video.
    write_video(str(path), video.transpose(0, 2, 3, 1), **kwargs)

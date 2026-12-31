import decord
import time

from torchvision import transforms
from torchvision.transforms import (CenterCrop, RandomHorizontalFlip,
                                    RandomResizedCrop, Resize)
decord.bridge.set_bridge('torch')

def VideoTransform(crop_size=128, scale=1.00, ratio=1.00, eval_tfm=False,
                   rand_flip='no'):
    if eval_tfm:
        transform = transforms.Compose(
            [Resize(size=crop_size, antialias=True), CenterCrop(crop_size)])
    else:
        if scale == 1.0 and ratio == 1.0:
            tfm_list = [Resize(size=crop_size, antialias=True),
                        CenterCrop(crop_size)]
        else:
            tfm_list = [Resize(size=int(crop_size/scale), antialias=True),
                        RandomResizedCrop(crop_size, (1./scale**2, 1), (1./ratio, ratio), antialias=True)]
        if rand_flip != 'no':
            tfm_list.append(RandomHorizontalFlip())
        transform = transforms.Compose(tfm_list)

    return transform


def read_video_with_retry(uri, retries=5, delay=1):
    """Return a decord.VideoReader for the given uri."""

    last_err = None
    for i in range(retries):
        try:
            vr = decord.VideoReader(uri)
            return vr
        except Exception as e:
            last_err = e
            print(f"Error reading {uri}, retrying ({i+1}/{retries}): {e}")
            time.sleep(delay)
    raise RuntimeError(f"Failed to read {uri} after {retries} retries: {last_err}")

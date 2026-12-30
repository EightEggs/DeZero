import numpy as np
from PIL import Image

from dezero import cuda
from dezero.utils import pair


class Compose:
    """Compose several transforms."""

    def __init__(self, transforms=None):
        self.transforms = list(transforms) if transforms is not None else []

    def __call__(self, img):
        for t in self.transforms:
            img = t(img)
        return img

    def __repr__(self):
        names = ", ".join(type(t).__name__ for t in self.transforms)
        return f"Compose([{names}])"


# =============================================================================
# Transforms for PIL Image
# =============================================================================
class Convert:
    def __init__(self, mode="RGB"):
        self.mode = mode

    def __call__(self, img):
        if self.mode == "BGR":
            img = img.convert("RGB")
            r, g, b = img.split()
            return Image.merge("RGB", (b, g, r))
        return img.convert(self.mode)

    def __repr__(self):
        return f"Convert(mode={self.mode!r})"


class Resize:
    def __init__(self, size, mode=Image.BILINEAR):
        self.size = pair(size)
        self.mode = mode

    def __call__(self, img):
        return img.resize(self.size, self.mode)

    def __repr__(self):
        return f"Resize(size={self.size}, mode={self.mode})"


class CenterCrop:
    def __init__(self, size):
        self.size = pair(size)

    def __call__(self, img):
        W, H = img.size
        OW, OH = self.size
        left = (W - OW) // 2
        top = (H - OH) // 2
        return img.crop((left, top, left + OW, top + OH))

    def __repr__(self):
        return f"CenterCrop(size={self.size})"


class ToArray:
    """Convert PIL Image to NumPy array with layout (C, H, W)."""

    def __init__(self, dtype=np.float32):
        self.dtype = dtype

    def __call__(self, img):
        if isinstance(img, cuda.array_types):
            return img.astype(self.dtype, copy=False)
        if isinstance(img, Image.Image):
            arr = np.asarray(img)
            if arr.ndim == 2:  # (H, W)
                arr = arr[np.newaxis, ...]  # → (1, H, W)
            elif arr.ndim == 3:  # (H, W, C)
                arr = arr.transpose(2, 0, 1)  # → (C, H, W)
            else:
                raise ValueError(f"Unsupported image shape: {arr.shape}")
            return arr.astype(self.dtype)
        raise TypeError(f"Unsupported input type: {type(img).__name__}")

    def __repr__(self):
        return f"ToArray(dtype={self.dtype})"


class ToPIL:
    """Convert NumPy array with layout (C, H, W) or (H, W) to PIL Image."""

    def __call__(self, array):
        if isinstance(array, Image.Image):
            return array
        array = cuda.as_numpy(array)
        if array.ndim == 2:  # (H, W)
            data = array
        elif array.ndim == 3:  # (C, H, W)
            data = array.transpose(1, 2, 0)
            if data.shape[-1] == 1:
                data = data[..., 0]
        else:
            raise ValueError(f"Unsupported array shape: {array.shape}")
        if data.dtype != np.uint8:
            data = np.clip(data, 0, 255).astype(np.uint8)
        return Image.fromarray(data)


class RandomHorizontalFlip:
    def __init__(self, p=0.5):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = p

    def __call__(self, img):
        if np.random.rand() >= self.p:
            return img
        if isinstance(img, Image.Image):
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        if isinstance(img, cuda.array_types):
            xp = cuda.get_array_module(img)
            return xp.ascontiguousarray(img[..., ::-1])
        raise TypeError(f"Unsupported input type: {type(img).__name__}")

    def __repr__(self):
        return f"RandomHorizontalFlip(p={self.p})"


# =============================================================================
# Transforms for NumPy / CuPy ndarray
# =============================================================================
class Normalize:
    """Normalize an array with mean and std.

    Supports scalar mean/std or per-channel (axis 0) sequences.
    """

    def __init__(self, mean=0, std=1):
        self.mean = mean
        self.std = std

    def __call__(self, array):
        xp = cuda.get_array_module(array)
        if xp is np and not isinstance(array, np.ndarray):
            array = np.asarray(array)
        mean = self._broadcast(self.mean, array, xp)
        std = self._broadcast(self.std, array, xp)
        return (array - mean) / std

    @staticmethod
    def _broadcast(value, array, xp):
        if np.isscalar(value):
            return value
        arr = (
            xp.asarray(value, dtype=array.dtype)
            if xp is np
            else cuda.as_gpu(value, dtype=array.dtype, like=array)
        )
        if arr.size == 1:
            return arr.item()
        if arr.ndim == 1:
            shape = (arr.size,) + (1,) * (array.ndim - 1)
            return arr.reshape(shape)
        return arr

    def __repr__(self):
        return f"Normalize(mean={self.mean}, std={self.std})"


class Flatten:
    def __call__(self, array):
        xp = cuda.get_array_module(array)
        return xp.ravel(array)


class AsType:
    def __init__(self, dtype=np.float32):
        self.dtype = dtype

    def __call__(self, array):
        return array.astype(self.dtype, copy=False)

    def __repr__(self):
        return f"AsType(dtype={self.dtype})"


ToFloat = AsType


class ToInt(AsType):
    def __init__(self, dtype=int):
        self.dtype = dtype

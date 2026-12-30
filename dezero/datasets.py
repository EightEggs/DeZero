from matplotlib import pyplot as plt
import numpy as np
import math
import gzip
from dezero import cuda
from dezero.transforms import Compose, Flatten, Normalize, ToFloat
from dezero.utils import get_file

class Dataset:
    def __init__(self, train=True, transform=None, target_transform=None):
        self.train = train
        self.transform = transform
        self.target_transform = target_transform
        if self.transform is None:
            self.transform = lambda x: x
        if self.target_transform is None:
            self.target_transform = lambda x: x

        self.data = None
        self.label = None
        self.prepare()

    def __getitem__(self, index):
        assert np.isscalar(index)
        if self.label is None:
            return self.transform(self.data[index]), None
        else:
            return self.transform(self.data[index]), self.target_transform(
                self.label[index]
            )

    def __len__(self):
        return len(self.data)

    def prepare(self):
        pass


def get_spiral(train=True):
    seed = 114 if train else 514
    np.random.seed(seed=seed)

    num_data, num_class, input_dim = 100, 3, 2
    data_size = num_class * num_data
    x = np.zeros((data_size, input_dim), dtype=np.float32)
    t = np.zeros(data_size, dtype=int)

    for j in range(num_class):
        for i in range(num_data):
            rate = i / num_data
            radius = 1.0 * rate
            theta = j * 4.0 + 4.0 * rate + np.random.randn() * 0.2
            ix = num_data * j + i
            x[ix] = np.array([radius * np.sin(theta), radius * np.cos(theta)]).flatten()
            t[ix] = j

    # Shuffle
    indices = np.random.permutation(num_data * num_class)
    x = x[indices]
    t = t[indices]
    return x, t


class Spiral(Dataset):
    def prepare(self):
        self.data, self.label = get_spiral(self.train)


class MNIST(Dataset):
    URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"  # mirror site
    IMAGE_SHAPE = (1, 28, 28)

    TRAIN_FILES = {
        "data": "train-images-idx3-ubyte.gz",
        "label": "train-labels-idx1-ubyte.gz",
    }
    TEST_FILES = {
        "data": "t10k-images-idx3-ubyte.gz",
        "label": "t10k-labels-idx1-ubyte.gz",
    }

    def __init__(
        self,
        train=True,
        transform=Compose([Flatten(), ToFloat(), Normalize(0.0, 255.0)]),
        target_transform=None,
    ):
        super().__init__(train, transform, target_transform)

    def prepare(self):
        files = self.TRAIN_FILES if self.train else self.TEST_FILES
        image_path = get_file(self.URL + files["data"])
        label_path = get_file(self.URL + files["label"])

        self.data = self._load_data(image_path)
        self.label = self._load_label(label_path)

    @staticmethod
    def _load_label(filepath):
        with gzip.open(filepath, "rb") as f:
            return np.frombuffer(f.read(), np.uint8, offset=8)

    @staticmethod
    def _load_data(filepath):
        with gzip.open(filepath, "rb") as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        return data.reshape(-1, *MNIST.IMAGE_SHAPE)

    def show(self, row=10, col=10):
        """Display row x col random samples as a grid."""
        if row <= 0 or col <= 0:
            raise ValueError("row and col must be positive")
        n = min(row * col, len(self.data))
        indices = np.random.choice(len(self.data), size=n, replace=False)
        samples = self.data[indices].reshape(row, col, 28, 28)

        # (row, col, H, W) → (row, H, col, W) → (row*H, col*W)
        grid = samples.transpose(0, 2, 1, 3).reshape(row * 28, col * 28)

        plt.imshow(grid, cmap="gray", interpolation="nearest")
        plt.axis("off")
        plt.show()

    @staticmethod
    def labels():
        return {i: str(i) for i in range(10)}


class DataLoader:
    def __init__(self, dataset, batch_size, shuffle=True, gpu=False):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(dataset) == 0:
            raise ValueError("dataset must be non-empty")
        if gpu and not cuda.gpu_enable:
            raise RuntimeError(
                "No GPU backend is available. Install CuPy or dpnp/dpctl, "
                "or use gpu=False."
            )

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.data_size = len(dataset)
        self.max_iter = math.ceil(self.data_size / batch_size)
        self.gpu = gpu

        self.reset()

    def reset(self):
        self.iteration = 0
        if self.shuffle:
            self.index = np.random.permutation(self.data_size)
        else:
            self.index = np.arange(self.data_size)

    def __iter__(self):
        self.reset()
        return self

    def __len__(self):
        return self.max_iter

    def __next__(self):
        if self.iteration >= self.max_iter:
            raise StopIteration

        start = self.iteration * self.batch_size
        end = start + self.batch_size
        batch_index = self.index[start:end]
        batch = [self.dataset[j] for j in batch_index]

        x = np.stack([example[0] for example in batch])
        t = np.stack([example[1] for example in batch])

        if self.gpu:
            x = cuda.as_gpu(x)
            t = cuda.as_gpu(t)

        self.iteration += 1
        return x, t

    def to_cpu(self):
        self.gpu = False
        return self

    def to_gpu(self):
        if not cuda.gpu_enable:
            raise RuntimeError(
                "No GPU backend is available. Install CuPy or dpnp/dpctl "
                "to use GPU mode."
            )
        self.gpu = True
        return self

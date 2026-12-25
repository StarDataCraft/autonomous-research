import torch as _t, torchvision as _tv
_t.manual_seed(0); _t.set_num_threads(2)
class _SyntheticMNIST(_t.utils.data.Dataset):
    """512 blurred random strokes, 1x28x28 in [0,1]; NOT the MNIST data."""
    def __init__(self, *a, transform=None, **k):
        g = _t.Generator().manual_seed(0); x = _t.zeros(512, 1, 28, 28)
        for i in range(512):
            p = _t.randint(6, 22, (4, 2), generator=g).float()
            for a_, b_ in zip(p[:-1], p[1:]):
                for s in _t.linspace(0, 1, 30):
                    r, c = (a_ + (b_ - a_) * s).round().int().tolist(); x[i, 0, r:r+2, c:c+2] = 1
        self.x, self.y = x, _t.randint(0, 10, (512,), generator=g)
    def __len__(self): return 512
    def __getitem__(self, i): return self.x[i], int(self.y[i])
_tv.datasets.MNIST = _SyntheticMNIST

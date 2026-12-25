import numpy as _n, tensorflow as _tf
_tf.random.set_seed(0)
def _fake_mnist(*a, **k):
    """640 random strokes as uint8 28x28 images; NOT the MNIST data."""
    g = _n.random.default_rng(0); x = _n.zeros((640, 28, 28), "uint8")
    for i in range(640):
        p = g.integers(6, 22, (4, 2))
        for a_, b_ in zip(p[:-1], p[1:]):
            for s in _n.linspace(0, 1, 30):
                r, c = _n.round(a_ + (b_ - a_) * s).astype(int); x[i, r:r+2, c:c+2] = 255
    y = g.integers(0, 10, 640); return (x[:512], y[:512]), (x[512:], y[512:])
_tf.keras.datasets.mnist.load_data = _fake_mnist

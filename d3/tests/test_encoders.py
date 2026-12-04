import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(os.environ.get("D3_SLOW") != "1",
                                reason="downloads XCLIP weights; run with D3_SLOW=1")


def test_xclip_shape_dtype_determinism():
    from d3repro.features.encoders import FrameEncoder
    enc = FrameEncoder("xclip-b16")
    x = np.random.default_rng(0).normal(size=(16, 3, 224, 224)).astype(np.float32)
    a, b = enc.encode(x), enc.encode(x)
    assert a.shape == (16, 768) and a.dtype == np.float16
    np.testing.assert_allclose(a.astype(np.float32), b.astype(np.float32), atol=1e-2)
    # XCLIP mixes information within groups of 8 consecutive frames (message tokens):
    # encoding frames 8..15 alone must equal the second half of the 16-frame call ...
    np.testing.assert_allclose(enc.encode(x[8:]).astype(np.float32), a[8:].astype(np.float32), atol=2e-2)
    # ... while changing frame 0 changes frame 1's feature (same group) but not frame 9's.
    y = x.copy(); y[0] = 0
    c = enc.encode(y).astype(np.float32)
    assert np.abs(c[1] - a[1]).max() > 1e-2
    np.testing.assert_allclose(c[9], a[9].astype(np.float32), atol=2e-2)
    with pytest.raises(ValueError):
        enc.encode(x[:5])

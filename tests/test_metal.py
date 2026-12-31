import unittest

import numpy as np

try:
    import mlx.core as mx
except ModuleNotFoundError:
    mx = None

if mx is not None:
    from texel.metal import MetalMatrix, supports_matvec


@unittest.skipUnless(mx and mx.metal.is_available(), "Requires MLX and Metal")
class MetalTests(unittest.TestCase):
    def assert_bits_equal(self, actual, expected):
        self.assertEqual(actual.dtype, mx.bfloat16)
        np.testing.assert_array_equal(
            np.asarray(actual.view(mx.uint16)), np.asarray(expected.view(mx.uint16))
        )

    def test_all_bit_patterns_and_embedding_rows(self):
        weight = mx.array(np.arange(65536, dtype=np.uint16).reshape(512, 128)).view(
            mx.bfloat16
        )
        matrix = MetalMatrix(weight)
        self.assert_bits_equal(matrix.unpack(), weight)
        for ids in [
            mx.array(-1),
            mx.array([[-512, 15, 15]]),
            mx.array([[511]], mx.uint32),
        ]:
            self.assert_bits_equal(matrix.gather(ids), weight[ids])
        for ids in [mx.array([-513, 512]), mx.array([512, 2**32 - 1], mx.uint32)]:
            self.assert_bits_equal(matrix.gather(ids), mx.zeros((2, 128), mx.bfloat16))

    def test_matvec_matches_mlx_with_and_without_bias(self):
        rng = np.random.default_rng(42)

        def sample(*shape):
            return mx.array(rng.standard_normal(shape, dtype=np.float32)).astype(
                mx.bfloat16
            )

        for rows, columns in [(12, 68), (20, 256), (192, 576), (256, 2048), (4096, 128)]:
            weight = sample(rows, columns)
            matrix = MetalMatrix(weight)
            self.assertLess(matrix.nbytes, weight.nbytes)
            bias = sample(rows)
            for x in [sample(columns), sample(1, 1, columns), sample(1, 5, columns)]:
                self.assert_bits_equal(matrix.project(x), x @ weight.T)
                self.assert_bits_equal(matrix.project(x, bias), mx.addmm(bias, x, weight.T))

    def test_split_reduction_falls_back_before_cancellation_changes_bits(self):
        self.assertFalse(supports_matvec(64, 64))
        self.assertFalse(supports_matvec(16, 256))
        self.assertTrue(supports_matvec(20, 256))
        weight = mx.zeros((16, 256), dtype=mx.bfloat16)
        weight[:, 0], weight[:, 4], weight[:, 128] = 2**30, -(2**30), 1
        x = mx.ones(256, dtype=mx.bfloat16)
        self.assert_bits_equal(MetalMatrix(weight).project(x), x @ weight.T)

    def test_rejects_invalid_dtypes_and_dimensions(self):
        with self.assertRaises(ValueError):
            MetalMatrix(mx.ones((16, 128)))
        with self.assertRaises(ValueError):
            MetalMatrix(mx.ones((128, 16), mx.bfloat16).T)
        matrix = MetalMatrix(mx.ones((16, 128), mx.bfloat16))
        with self.assertRaises(ValueError):
            matrix.gather(mx.array([1.0]))
        with self.assertRaises(ValueError):
            matrix.project(mx.ones((2, 64), mx.bfloat16))
        with self.assertRaises(ValueError):
            matrix.project(mx.ones(128, mx.bfloat16), bias=mx.ones(4, mx.bfloat16))

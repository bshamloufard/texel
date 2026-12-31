import unittest

import numpy as np

from texel.codec import is_supported, pack


class CodecTests(unittest.TestCase):
    def test_panel_layout_and_zero_tag_collision(self):
        words = np.full((4, 128), 0x3F00, dtype=np.uint16)
        words[0, :4] = [0x3801, 0x3902, 0x3A03, 0x3B04]
        words[1, :4] = [0xBC05, 0xBD06, 0xBE07, 0xBF08]
        words[2:, :4] = 0x3800
        words[0, 4] = 0x7FC0

        packed = pack(words)
        self.assertEqual(packed.base, 56)
        np.testing.assert_array_equal(
            packed.payload[:6], [0x04030201, 0x08070605, 0, 0, 1, 0]
        )
        np.testing.assert_array_equal(packed.payload[128:131], [0xF3E2D1C0, 0, 0])
        np.testing.assert_array_equal(packed.literals[:8], words[2:, :4].ravel())
        np.testing.assert_array_equal(packed.literals[8:], words[:2, 4:8].ravel())
        np.testing.assert_array_equal(packed.unpack(), words)

    def test_every_word_in_every_group_position(self):
        values = np.arange(65536, dtype=np.uint16)
        words = values.repeat(4).reshape(-1, 128).repeat(2, axis=0)
        np.testing.assert_array_equal(pack(words).unpack(), words)

    def test_literal_indices_span_chunks(self):
        words = np.full((1028, 1024), 0x3F80, dtype=np.uint16)
        words[0, 0] = 0
        words[-1, -1] = 0x8000
        packed = pack(words)
        self.assertEqual(packed.nbytes, words.size * 3 // 2 + 32)
        np.testing.assert_array_equal(packed.unpack(), words)

    def test_no_escapes_still_provides_a_metal_buffer(self):
        words = np.full((4, 128), 0x3F80, dtype=np.uint16)
        packed = pack(words)
        np.testing.assert_array_equal(packed.literals, np.zeros(8, dtype=np.uint16))
        np.testing.assert_array_equal(packed.unpack(), words)

    def test_invalid_inputs(self):
        self.assertTrue(is_supported(4, 128))
        self.assertFalse(is_supported(1 << 24, 128))
        for shape in [(0, 128), (4, 0), (2, 128), (4, 129), (512,)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                pack(np.empty(shape, dtype=np.uint16))
        with self.assertRaises(ValueError):
            pack(np.empty((4, 128), dtype=np.float16))

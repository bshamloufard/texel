import unittest
from dataclasses import replace
from importlib.util import find_spec

if find_spec("mlx") and find_spec("mlx_lm"):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models import gpt2, llama, qwen2

    from texel.benchmark import Request, compare, measure
    from texel.model import PackedEmbedding, PackedLinear, pack_model
else:
    mx = None


@unittest.skipUnless(mx and mx.metal.is_available(), "Requires MLX-LM and Metal")
class ModelTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(123)

    def test_tied_and_untied_heads(self):
        for family, tied in [(qwen2, True), (llama, False)]:
            with self.subTest(model=family.__name__):
                args = family.ModelArgs(
                    model_type=family.__name__,
                    hidden_size=128,
                    intermediate_size=256,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    rms_norm_eps=1e-5,
                    vocab_size=512,
                    tie_word_embeddings=tied,
                )
                model = family.Model(args)
                model.set_dtype(mx.bfloat16)
                model.eval()
                result = compare(model, Request((3, 7, 19, 5), 6))
                self.assertEqual(len(result.tokens), 6)
                self.assertGreater(result.packed.decode_tps, 0)
                self.assertIsInstance(model.model.embed_tokens, PackedEmbedding)
                self.assertIn("model.layers.1.self_attn.k_proj", result.packing.layers)
                self.assertEqual("lm_head" in result.packing.layers, not tied)
                self.assertLess(result.packing.packed_bytes, result.packing.original_bytes)

    def test_fused_qkv_and_position_embeddings(self):
        model = gpt2.Model(
            gpt2.ModelArgs(
                model_type="gpt2",
                n_ctx=128,
                n_embd=128,
                n_head=4,
                n_layer=1,
                n_positions=128,
                layer_norm_epsilon=1e-5,
                vocab_size=256,
            )
        )
        model.set_dtype(mx.bfloat16)
        model.eval()
        request = Request((1, 7), 1)
        trace, timing = measure(model, request)
        self.assertIsNone(timing.decode_tps)
        result = compare(model, Request(request.prompt, 5, frozenset(trace.tokens)))
        self.assertEqual(result.tokens, trace.tokens)
        self.assertIn("model.h.0.attn.c_attn", result.packing.layers)
        self.assertIn("model.wpe", result.packing.layers)
        with self.assertRaisesRegex(ValueError, "cache"):
            trace.verify(replace(trace, cache=b"changed"))

        model.model.ln_f.weight = mx.full((128,), float("nan"), dtype=mx.bfloat16)
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            measure(model, request)

    def test_shared_modules_are_replaced_once(self):
        model = nn.Module()
        layer = nn.Linear(128, 64)
        layer.set_dtype(mx.bfloat16)
        model.layers = [layer, {"again": layer}]
        model.embedding = nn.Embedding(64, 128)
        model.embedding.weight = layer.weight
        model.eval()
        report = pack_model(model)
        self.assertIsInstance(model.layers[0], PackedLinear)
        self.assertIs(model.layers[0], model.layers[1]["again"])
        self.assertIs(model.layers[0].matrix, model.embedding.matrix)
        self.assertFalse(model.layers[0].training)
        self.assertEqual(report.original_bytes, layer.weight.nbytes)
        self.assertEqual(report.packed_bytes, model.embedding.matrix.nbytes)
        self.assertEqual(pack_model(model).layers, ())

    def test_unsupported_or_larger_matrices_remain_untouched(self):
        class CustomLinear(nn.Linear):
            pass

        model = nn.Module()
        model.layers = [
            nn.Linear(128, 64),
            nn.Linear(127, 64),
            nn.Linear(256, 16),
            CustomLinear(128, 64),
            nn.Linear(128, 64),
        ]
        model.set_dtype(mx.bfloat16)
        model.layers[0].set_dtype(mx.float32)
        bits = mx.arange(128 * 64, dtype=mx.uint16).reshape(128, 64)
        model.layers[-1].weight = mx.contiguous(bits.T).view(mx.bfloat16)
        self.assertEqual(pack_model(model).layers, ())

    def test_request_rejects_invalid_limits_and_ids(self):
        for prompt, limit in [((), 1), ((1,), 0), ((1,), 1.5), ((-1,), 1), ((2**32,), 2)]:
            with self.subTest(prompt=prompt, limit=limit), self.assertRaises(ValueError):
                Request(prompt, limit)

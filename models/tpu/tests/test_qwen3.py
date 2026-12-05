"""CPU parity of the Qwen3 TPU plug-in against Transformers on the tiny config.

Full-size BF16 parity (Qwen3-32B logits fixtures) is a separate follow-up; these
tests pin the layer graph, weight mapping, sharding and cache use with a
random-weight float32 model that ``transformers.Qwen3ForCausalLM`` can run.
"""

from __future__ import annotations

import json
import os
import re
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=2")
jax = pytest.importorskip("jax")
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_torch = pytest.importorskip("safetensors.torch")

import jax.numpy as jnp  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from resin import Engine, SamplingParams, SchedulerConfig  # noqa: E402
from resin.backend.tpu.buckets import ShapeBuckets  # noqa: E402
from resin.backend.tpu.kernels import Fp8Weight  # noqa: E402
from resin.backend.tpu.mesh import make_mesh  # noqa: E402
from resin.backend.tpu.runner import TpuRunner  # noqa: E402
from resin.models.qwen3.config import tiny_qwen3_config  # noqa: E402
from resin_models_tpu.qwen3 import load_model  # noqa: E402

MAX_SEQ_LEN = 64
PAGE_TOKENS = 4
BUCKETS = ShapeBuckets(decode_seqs=(2, 4), prefill_tokens=(8, 16, 32))
PROMPTS = [[3, 1, 4, 1, 5, 9, 2], [6, 5], [3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 7, 1]]


def _reference_checkpoint(directory: Path, *, tied: bool = False) -> torch.nn.Module:
    """Save a random-weight tiny Qwen3 and return the Transformers reference."""

    values = tiny_qwen3_config()
    values["tie_word_embeddings"] = tied
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(
        transformers.Qwen3Config.from_dict(values)
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim == 1:
                parameter.copy_(1.0 + 0.25 * torch.randn_like(parameter))
            else:
                parameter.normal_(0.0, 0.5 / parameter.shape[-1] ** 0.5 * 4)
    model.save_pretrained(directory)
    return model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory) -> tuple[Path, torch.nn.Module]:
    directory = tmp_path_factory.mktemp("qwen3-tiny")
    return directory, _reference_checkpoint(directory)


def _reference_logits(model: torch.nn.Module, tokens: list[int]) -> np.ndarray:
    with torch.no_grad():
        return model(torch.tensor([tokens])).logits[0].numpy()


def _reference_greedy(model: torch.nn.Module, prompt: list[int], count: int):
    tokens = list(prompt)
    for _ in range(count):
        tokens.append(int(np.argmax(_reference_logits(model, tokens)[-1])))
    return tokens[len(prompt) :]


def _runner(directory: Path, tp: int = 1, *, prefill_chunk_size=None, **options):
    devices = jax.devices("cpu")
    if len(devices) < tp:
        pytest.skip(f"needs {tp} host devices; set XLA_FLAGS before importing jax")  # ty: ignore[too-many-positional-arguments]
    mesh = make_mesh(tp, devices)
    options.setdefault("quantization", "none")
    options.setdefault("kv_dtype", jnp.float32)
    model, params = load_model(directory, mesh, page_tokens=PAGE_TOKENS, **options)
    runner = TpuRunner(
        model,
        params,
        mesh=mesh,
        max_seq_len=MAX_SEQ_LEN,
        max_num_seqs=4,
        max_batch_tokens=32,
        prefill_chunk_size=prefill_chunk_size,
        buckets=BUCKETS,
        cache_slab_capacity=64,
    )
    return runner, params


def _engine(runner: TpuRunner) -> Engine:
    return Engine(
        runner,
        max_running_requests=4,
        context_length=MAX_SEQ_LEN,
        scheduler_config=SchedulerConfig(max_batch_tokens=32),
        enable_metrics=False,
    )


def _generate(engine: Engine, prompts, **sampling) -> list[list[int]]:
    sampling.setdefault("temperature", 0.0)
    leases = [
        engine.submit(prompt, sampling_params=SamplingParams(**sampling))
        for prompt in prompts
    ]
    outputs: dict[int, list[int]] = {int(lease): [] for lease in leases}
    while engine.has_work():
        for event in engine.step():
            outputs[event.request_id].append(event.token_id)
    return [outputs[int(lease)] for lease in leases]


class TestGreedyParity:
    @pytest.mark.parametrize("tp", [1, 2])
    def test_generation_matches_transformers(self, checkpoint, tp) -> None:
        directory, reference = checkpoint
        # Chunks of 5 tokens straddle the 4-token pages and continue prefill.
        runner, _ = _runner(directory, tp, prefill_chunk_size=5)
        with closing(_engine(runner)) as engine:
            outputs = _generate(engine, PROMPTS, max_output_tokens=10)
        assert runner.compilations_after_warmup == 0
        assert outputs == [_reference_greedy(reference, p, 10) for p in PROMPTS]

    def test_logprobs_match_transformers(self, checkpoint) -> None:
        directory, reference = checkpoint
        runner, _ = _runner(directory)
        prompt = PROMPTS[0]
        with closing(_engine(runner)) as engine:
            lease = engine.submit(
                prompt,
                sampling_params=SamplingParams(
                    temperature=0.0,
                    max_output_tokens=4,
                    logprobs=True,
                    prompt_logprobs=True,
                ),
            )
            events = []
            while engine.has_work():
                events.extend(engine.step())
        tokens = [event.token_id for event in events]
        logits = _reference_logits(reference, prompt + tokens)
        expected = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        for index, event in enumerate(events):
            assert event.logprobs is not None
            assert event.logprobs.logprob == pytest.approx(
                expected[len(prompt) - 1 + index, tokens[index]], abs=1e-3
            )
        scores = lease.prompt_logprobs
        assert scores is not None
        for position in range(1, len(prompt)):
            score = scores[position]
            assert score is not None
            assert score.logprob == pytest.approx(
                expected[position - 1, prompt[position]], abs=1e-3
            )

    def test_tied_embeddings_match_transformers(self, tmp_path) -> None:
        reference = _reference_checkpoint(tmp_path, tied=True)
        runner, params = _runner(tmp_path)
        assert not (tmp_path / "lm_head.weight").exists()
        with closing(_engine(runner)) as engine:
            outputs = _generate(engine, PROMPTS[:2], max_output_tokens=6)
        assert outputs == [_reference_greedy(reference, p, 6) for p in PROMPTS[:2]]
        assert params.lm_head.shape == params.embed.shape


class TestFp8Weights:
    def test_linear_weights_are_quantized_and_sharded(self, checkpoint) -> None:
        directory, _ = checkpoint
        _, params = _runner(directory, 2, quantization="fp8")
        layer = params.layers[0]
        for name in ("qkv", "gate_up"):
            weight = getattr(layer, name)
            assert isinstance(weight, Fp8Weight)
            assert weight.qvalue.dtype == jnp.float8_e4m3fn
            assert weight.qvalue.sharding.spec == P("tp", None)
            assert weight.scale.sharding.spec == P("tp")
        assert layer.qkv.qvalue.shape == (128, 32)
        assert layer.gate_up.qvalue.shape == (128, 32)
        for name in ("o", "down"):
            weight = getattr(layer, name)
            assert weight.qvalue.sharding.spec == P(None, "tp")
            assert weight.scale.sharding.is_fully_replicated
        assert params.embed.sharding.is_fully_replicated
        assert params.lm_head.sharding.spec == P("tp", None)
        assert params.rope_cache is not None
        assert params.rope_cache[0].sharding.is_fully_replicated
        assert params.rope_cache[1].sharding.is_fully_replicated

    def test_tp2_fp8_matches_tp1_with_per_shard_packing_and_sequence_parallel(
        self, checkpoint, tmp_path
    ) -> None:
        directory, _ = checkpoint
        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("needs 2 host devices")  # ty: ignore[too-many-positional-arguments]

        def _prompt_and_next_logits(tp: int, *, sp_min_tokens: int = 512) -> np.ndarray:
            mesh = make_mesh(tp, devices)
            model, params = load_model(
                directory,
                mesh,
                page_tokens=PAGE_TOKENS,
                quantization="fp8",
                kv_dtype=jnp.float32,
            )
            model.sequence_parallel_min_tokens = sp_min_tokens
            runner = TpuRunner(
                model,
                params,
                mesh=mesh,
                max_seq_len=MAX_SEQ_LEN,
                max_num_seqs=4,
                max_batch_tokens=32,
                buckets=BUCKETS,
                cache_slab_capacity=64,
            )
            with closing(_engine(runner)) as engine:
                lease = engine.submit(
                    PROMPTS[2],
                    sampling_params=SamplingParams(
                        temperature=0.0,
                        max_output_tokens=2,
                        logprobs=True,
                        prompt_logprobs=True,
                    ),
                )
                events = []
                while engine.has_work():
                    events.extend(engine.step())
            assert runner.compilations_after_warmup == 0
            prompt_lps = [
                score.logprob
                for score in (lease.prompt_logprobs or [])
                if score is not None
            ]
            step_lps = [ev.logprobs.logprob for ev in events if ev.logprobs is not None]
            return np.array(prompt_lps + step_lps, dtype=np.float32)

        tp1_lps = _prompt_and_next_logits(1)
        tp2_rep_lps = _prompt_and_next_logits(2, sp_min_tokens=512)
        tp2_sp_lps = _prompt_and_next_logits(2, sp_min_tokens=8)
        np.testing.assert_allclose(tp2_rep_lps, tp1_lps, rtol=1e-2, atol=5e-2)
        np.testing.assert_allclose(tp2_sp_lps, tp1_lps, rtol=1e-2, atol=5e-2)

        # Exercise head_dim=128, bfloat16 fused QKV norm+RoPE+pack + prepared=True RPA on TP=2 vs TP=1.
        hd128_dir = tmp_path / "qwen3-hd128"
        hd128_dir.mkdir()
        values = tiny_qwen3_config()
        values.update(
            {
                "head_dim": 128,
                "hidden_size": 256,
                "intermediate_size": 256,
                "torch_dtype": "bfloat16",
                "dtype": "bfloat16",
            }
        )
        torch.manual_seed(11)
        hd_model = (
            transformers.Qwen3ForCausalLM(transformers.Qwen3Config.from_dict(values))
            .to(torch.bfloat16)
            .eval()
        )
        hd_model.save_pretrained(hd128_dir)

        outs = []
        for tp, sync_scale in ((1, False), (2, False), (2, True)):
            mesh = make_mesh(tp, devices)
            m, p = load_model(
                hd128_dir,
                mesh,
                page_tokens=8,
                quantization="fp8",
                kv_dtype=jnp.float8_e4m3fn,
            )
            m.sequence_parallel_min_tokens = 8
            m.sync_tp_scale = sync_scale
            m._force_fused_qkv_pack_interpret = True
            import functools as _ft

            from resin.backend.tpu.kernels import ragged_paged_attention

            m.impl = _ft.partial(
                ragged_paged_attention,
                d_block_sizes=(1, 8, 1, 8),
                m_block_sizes=(4, 8, 4, 8),
                interpret=True,
            )
            r = TpuRunner(
                m,
                p,
                mesh=mesh,
                max_seq_len=32,
                max_num_seqs=2,
                max_batch_tokens=16,
                buckets=ShapeBuckets(decode_seqs=(2,), prefill_tokens=(8, 16)),
                cache_slab_capacity=32,
            )
            with closing(
                Engine(
                    r,
                    max_running_requests=2,
                    context_length=32,
                    scheduler_config=SchedulerConfig(max_batch_tokens=16),
                    enable_metrics=False,
                )
            ) as eng:
                lease = eng.submit(
                    PROMPTS[0],
                    sampling_params=SamplingParams(
                        temperature=0.0, max_output_tokens=2, logprobs=True
                    ),
                )
                evs = []
                while eng.has_work():
                    evs.extend(eng.step())
                del lease
            assert r.compilations_after_warmup == 0
            outs.append([ev.logprobs.logprob for ev in evs if ev.logprobs is not None])
        np.testing.assert_allclose(outs[1], outs[0], rtol=2e-2, atol=5e-2)
        np.testing.assert_allclose(outs[2], outs[0], rtol=2e-2, atol=5e-2)

    def test_sequence_parallel_prefill_fusion_jaxpr_and_tpu7x_export(self) -> None:
        import unittest.mock as mock

        from jax import export
        from jax._src import tpu_info
        from jax._src.pallas.mosaic import lowering as mosaic_lowering
        from jax.sharding import NamedSharding

        from resin.backend.tpu.arena import KV_PARTITION, KvCacheSpec
        from resin.backend.tpu.kernels import ragged_paged_attention
        from resin.backend.tpu.metadata import AttentionMetadata, ModelInputs
        from resin.models.qwen3.config import Qwen3Config
        from resin_models_tpu.qwen3.model import (
            COLUMN,
            ROW,
            LayerParams,
            Qwen3Model,
            Qwen3Params,
        )

        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("needs 2 host devices")  # ty: ignore[too-many-positional-arguments]

        cfg = Qwen3Config(
            vocab_size=1024,
            hidden_size=5120,
            intermediate_size=25600,
            num_hidden_layers=3,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=4096,
            rms_norm_eps=1e-6,
            rope_theta=1e6,
            eos_token_id=2,
            bos_token_id=1,
            dtype="bfloat16",
        )
        v7x_info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion("7x"), 1)
        mesh = make_mesh(2, devices)
        rep = NamedSharding(mesh, P())
        col = NamedSharding(mesh, COLUMN)
        row = NamedSharding(mesh, ROW)
        sc_col = NamedSharding(mesh, P("tp"))
        cache_sh = NamedSharding(mesh, KV_PARTITION)

        def _fp8_sds(shape, qsh, ssh):
            return Fp8Weight(
                jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn, sharding=qsh),
                jax.ShapeDtypeStruct((shape[0],), jnp.float32, sharding=ssh),
            )

        lp = LayerParams(
            input_norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            q_norm=jax.ShapeDtypeStruct((128,), jnp.bfloat16, sharding=rep),
            k_norm=jax.ShapeDtypeStruct((128,), jnp.bfloat16, sharding=rep),
            post_norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            qkv=_fp8_sds((10240, 5120), col, sc_col),
            o=_fp8_sds((5120, 8192), row, rep),
            gate_up=_fp8_sds((51200, 5120), col, sc_col),
            down=_fp8_sds((5120, 25600), row, rep),
        )
        params = Qwen3Params(
            embed=jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16, sharding=rep),
            layers=(lp, lp, lp),
            norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            lm_head=jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16, sharding=col),
            rope_cache=(
                jax.ShapeDtypeStruct((4096, 128), jnp.float32, sharding=rep),
                jax.ShapeDtypeStruct((4096, 128), jnp.float32, sharding=rep),
            ),
        )
        spec = KvCacheSpec(3, 8, 128, 256, jnp.float8_e4m3fn)
        kv_sds = jax.ShapeDtypeStruct(
            (64, *spec.page_shape(2)), jnp.float8_e4m3fn, sharding=cache_sh
        )
        caches = ((kv_sds, kv_sds, kv_sds),)

        def _iter_outer_eqns(jaxpr_obj):
            jaxpr = jaxpr_obj.jaxpr if hasattr(jaxpr_obj, "jaxpr") else jaxpr_obj
            for eqn in jaxpr.eqns:
                yield eqn
                if eqn.primitive.name == "pallas_call":
                    continue
                for val in eqn.params.values():
                    if hasattr(val, "jaxpr") or hasattr(val, "eqns"):
                        yield from _iter_outer_eqns(val)
                    elif isinstance(val, (tuple, list)):
                        for item in val:
                            if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                                yield from _iter_outer_eqns(item)

        def _inp(toks: int) -> ModelInputs:
            return ModelInputs(
                input_ids=jax.ShapeDtypeStruct((toks,), jnp.int32, sharding=rep),
                positions=jax.ShapeDtypeStruct((toks,), jnp.int32, sharding=rep),
                logits_indices=jax.ShapeDtypeStruct((320,), jnp.int32, sharding=rep),
                attention=AttentionMetadata(
                    jax.ShapeDtypeStruct((320,), jnp.int32, sharding=rep),
                    (jax.ShapeDtypeStruct((320 * 17,), jnp.int32, sharding=rep),),
                    jax.ShapeDtypeStruct((321,), jnp.int32, sharding=rep),
                    jax.ShapeDtypeStruct((3,), jnp.int32, sharding=rep),
                ),
            )

        with (
            mock.patch(
                "resin.backend.tpu.kernels.norm_rope.get_tpu_version", return_value=7
            ),
            mock.patch(
                "resin.backend.tpu.kernels.fp8_matmul.get_tpu_version", return_value=7
            ),
            mock.patch(
                "resin.backend.tpu.kernels.collective_fp8_matmul.get_tpu_version",
                return_value=7,
            ),
            mock.patch(
                "resin.backend.tpu.kernels.ragged_paged_attention.get_tpu_version",
                return_value=7,
            ),
            mock.patch(
                "resin.backend.tpu.kernels.ragged_paged_attention.pltpu.get_tpu_info",
                return_value=v7x_info,
            ),
            mock.patch.object(tpu_info, "get_tpu_info", return_value=v7x_info),
            mock.patch.object(
                mosaic_lowering.tpu_info, "get_tpu_info", return_value=v7x_info
            ),
            mock.patch(
                "jax._src.pallas.mosaic.pallas_call_registration.tpu_info.get_tpu_info",
                return_value=v7x_info,
            ),
            mock.patch("resin_models_tpu.qwen3.model.get_tpu_version", return_value=7),
        ):
            per_die_model = Qwen3Model(
                cfg,
                mesh,
                jnp.float8_e4m3fn,
                page_tokens=256,
                impl=ragged_paged_attention,
            )
            sync_model = Qwen3Model(
                cfg,
                mesh,
                jnp.float8_e4m3fn,
                page_tokens=256,
                sync_tp_scale=True,
                impl=ragged_paged_attention,
            )

            for sp_tokens in (512, 1024, 2048, 4096):
                inp = _inp(sp_tokens)
                per_die_prims = [
                    e.primitive.name
                    for e in _iter_outer_eqns(
                        jax.make_jaxpr(per_die_model.hidden_states)(params, caches, inp)
                    )
                ]
                assert "pad" not in per_die_prims
                assert "transpose" not in per_die_prims
                assert "pmax" not in per_die_prims

                sync_eqns = list(
                    _iter_outer_eqns(
                        jax.make_jaxpr(sync_model.hidden_states)(params, caches, inp)
                    )
                )
                sync_prims = [e.primitive.name for e in sync_eqns]
                assert "pad" not in sync_prims
                # The XLA absmax-quantize fallback may transpose a per-token scale.
                assert all(
                    e.invars[0].aval.shape in ((sp_tokens, 1), (1, sp_tokens))
                    for e in sync_eqns
                    if e.primitive.name == "transpose"
                )
                assert sync_prims.count("pmax") == 2 * cfg.num_hidden_layers

            scoped_vmem_re = re.compile(r"size\\22:\s*([0-9]+)")
            hbm_colors = (
                r"\22output_memory_space_colors\22: "
                r"[{\22color\22:0,\22shape_index\22:[0]},{\22color\22:0,\22shape_index\22:[1]}]"
            )
            for exp_tokens in (1024, 2048, 4096):
                mlir_txt = export.export(
                    jax.jit(per_die_model.hidden_states, donate_argnums=(1,)),
                    platforms=["tpu"],
                )(params, caches, _inp(exp_tokens)).mlir_module()
                assert "qkv_norm_rope_pack_512_32_4" in mlir_txt
                assert "unpack_attn_fp8_quant_512_4096" in mlir_txt
                if exp_tokens == 1024:
                    assert "fused_add_rms_norm_fp8_quant_256_5120" in mlir_txt
                    assert "stablehlo.reduce_scatter" in mlir_txt
                else:
                    assert "fused_add2_rms_norm_fp8_quant_256_5120" in mlir_txt
                    assert "fp8_w8a8_async_rs_1024_1280_4096" in mlir_txt
                    assert "fp8_w8a8_async_rs_1024_2560_2560" in mlir_txt
                    assert "stablehlo.reduce_scatter" not in mlir_txt
                    custom_lines = [
                        ln for ln in mlir_txt.splitlines() if "tpu_custom_call" in ln
                    ]
                    async_rs_lines = [
                        ln
                        for ln in custom_lines
                        if 'kernel_name = "fp8_w8a8_async_rs_' in ln
                    ]
                    add2_lines = [
                        ln
                        for ln in custom_lines
                        if 'kernel_name = "fused_add2_rms_norm_fp8_quant_' in ln
                    ]
                    fp8_lines = [
                        ln for ln in custom_lines if 'kernel_name = "fp8_' in ln
                    ]
                    assert len(async_rs_lines) == 2 * cfg.num_hidden_layers
                    assert len(add2_lines) == 2 * cfg.num_hidden_layers - 1
                    assert all(hbm_colors in ln for ln in async_rs_lines)
                    assert all(
                        int(m.group(1)) <= 48 * 1024**2
                        for ln in fp8_lines
                        if (m := scoped_vmem_re.search(ln))
                    )
                    assert all(
                        int(m.group(1)) <= 32 * 1024**2
                        for ln in add2_lines
                        if (m := scoped_vmem_re.search(ln))
                    )
                    assert (
                        sum(
                            1
                            for ln in mlir_txt.splitlines()
                            if "stablehlo.slice" in ln and "bf16>" in ln
                        )
                        == 1
                    )

            no_async_rs_model = Qwen3Model(
                cfg,
                mesh,
                jnp.float8_e4m3fn,
                page_tokens=256,
                prefill_sp_async_rs=False,
                impl=ragged_paged_attention,
            )
            no_async_rs_mlir = export.export(
                jax.jit(no_async_rs_model.hidden_states, donate_argnums=(1,)),
                platforms=["tpu"],
            )(params, caches, _inp(4096)).mlir_module()
            assert "fused_add_rms_norm_fp8_quant_256_5120" in no_async_rs_mlir
            assert "fp8_w8a8_async_rs_" not in no_async_rs_mlir
            assert "stablehlo.reduce_scatter" in no_async_rs_mlir

            dec_sync_prims = [
                e.primitive.name
                for e in _iter_outer_eqns(
                    jax.make_jaxpr(sync_model.hidden_states)(params, caches, _inp(320))
                )
            ]
            assert dec_sync_prims.count("pmax") >= 2 * cfg.num_hidden_layers

            sync_mlir = export.export(
                jax.jit(sync_model.hidden_states, donate_argnums=(1,)),
                platforms=["tpu"],
            )(params, caches, _inp(4096)).mlir_module()
            assert "unpack_attn_absmax_512_4096" in sync_mlir

            with mock.patch(
                "resin_models_tpu.qwen3.model.get_tpu_version", return_value=6
            ):
                for v6_tokens in (320, 1024):
                    v6_pallas = [
                        e.params.get("name", "")
                        for e in _iter_outer_eqns(
                            jax.make_jaxpr(per_die_model.hidden_states)(
                                params, caches, _inp(v6_tokens)
                            )
                        )
                        if e.primitive.name == "pallas_call"
                    ]
                    assert all("unpack_attn_" not in name for name in v6_pallas)

    def test_offline_tpu_v7x_mosaic_mlir_export(self) -> None:
        import unittest.mock as mock

        from jax import export
        from jax._src import tpu_info
        from jax._src.pallas.mosaic import lowering as mosaic_lowering
        from jax.sharding import NamedSharding

        from resin.backend.tpu.arena import KV_PARTITION, KvCacheSpec
        from resin.backend.tpu.kernels import ragged_paged_attention
        from resin.backend.tpu.metadata import AttentionMetadata, ModelInputs
        from resin.models.qwen3.config import Qwen3Config
        from resin_models_tpu.qwen3.model import (
            COLUMN,
            ROW,
            DecodeMatmulMode,
            LayerParams,
            Qwen3Model,
            Qwen3Params,
        )

        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("needs 2 host devices")  # ty: ignore[too-many-positional-arguments]

        cfg = Qwen3Config(
            vocab_size=1024,
            hidden_size=5120,
            intermediate_size=25600,
            num_hidden_layers=2,
            num_attention_heads=64,
            num_key_value_heads=8,
            head_dim=128,
            max_position_embeddings=4096,
            rms_norm_eps=1e-6,
            rope_theta=1e6,
            eos_token_id=2,
            bos_token_id=1,
            dtype="bfloat16",
        )
        v7x_info = tpu_info.get_tpu_info_for_chip(tpu_info.ChipVersion("7x"), 1)
        mesh = make_mesh(2, devices)
        rep = NamedSharding(mesh, P())
        col = NamedSharding(mesh, COLUMN)
        row = NamedSharding(mesh, ROW)
        sc_col = NamedSharding(mesh, P("tp"))
        cache_sh = NamedSharding(mesh, KV_PARTITION)

        def _fp8_sds(shape, qsh, ssh):
            return Fp8Weight(
                jax.ShapeDtypeStruct(shape, jnp.float8_e4m3fn, sharding=qsh),
                jax.ShapeDtypeStruct((shape[0],), jnp.float32, sharding=ssh),
            )

        lp = LayerParams(
            input_norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            q_norm=jax.ShapeDtypeStruct((128,), jnp.bfloat16, sharding=rep),
            k_norm=jax.ShapeDtypeStruct((128,), jnp.bfloat16, sharding=rep),
            post_norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            qkv=_fp8_sds((10240, 5120), col, sc_col),
            o=_fp8_sds((5120, 8192), row, rep),
            gate_up=_fp8_sds((51200, 5120), col, sc_col),
            down=_fp8_sds((5120, 25600), row, rep),
        )
        params = Qwen3Params(
            embed=jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16, sharding=rep),
            layers=(lp, lp),
            norm=jax.ShapeDtypeStruct((5120,), jnp.bfloat16, sharding=rep),
            lm_head=jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16, sharding=col),
            rope_cache=(
                jax.ShapeDtypeStruct((4096, 128), jnp.float32, sharding=rep),
                jax.ShapeDtypeStruct((4096, 128), jnp.float32, sharding=rep),
            ),
        )
        spec = KvCacheSpec(2, 8, 128, 256, jnp.float8_e4m3fn)
        caches = (
            (
                jax.ShapeDtypeStruct(
                    (64, *spec.page_shape(2)), jnp.float8_e4m3fn, sharding=cache_sh
                ),
                jax.ShapeDtypeStruct(
                    (64, *spec.page_shape(2)), jnp.float8_e4m3fn, sharding=cache_sh
                ),
            ),
        )
        with (
            mock.patch(
                "resin.backend.tpu.kernels.norm_rope.get_tpu_version", return_value=7
            ),
            mock.patch(
                "resin.backend.tpu.kernels.fp8_matmul.get_tpu_version", return_value=7
            ),
            mock.patch(
                "resin.backend.tpu.kernels.collective_fp8_matmul.get_tpu_version",
                return_value=7,
            ),
            mock.patch(
                "resin.backend.tpu.kernels.ragged_paged_attention.get_tpu_version",
                return_value=7,
            ),
            mock.patch(
                "resin.backend.tpu.kernels.ragged_paged_attention.pltpu.get_tpu_info",
                return_value=v7x_info,
            ),
            mock.patch.object(tpu_info, "get_tpu_info", return_value=v7x_info),
            mock.patch.object(
                mosaic_lowering.tpu_info, "get_tpu_info", return_value=v7x_info
            ),
            mock.patch(
                "jax._src.pallas.mosaic.pallas_call_registration.tpu_info.get_tpu_info",
                return_value=v7x_info,
            ),
            mock.patch("resin_models_tpu.qwen3.model.get_tpu_version", return_value=7),
        ):
            export_variants: tuple[tuple[DecodeMatmulMode, bool], ...] = (
                ("auto", False),
                ("pallas", False),
                ("xla", False),
                ("auto", True),
            )
            for mode, sync_tp_scale in export_variants:
                model = Qwen3Model(
                    cfg,
                    mesh,
                    jnp.float8_e4m3fn,
                    page_tokens=256,
                    decode_matmul_mode=mode,
                    impl=ragged_paged_attention,
                    sync_tp_scale=sync_tp_scale,
                )
                if mode == "auto":
                    assert model._resolve_prefill_matmul_backend(512) == "xla"
                    assert model._resolve_prefill_matmul_backend(1024) == "xla"
                    assert model._resolve_prefill_matmul_backend(2048) == "pallas"
                    assert model._resolve_prefill_matmul_backend(4096) == "pallas"
                    assert model._resolve_prefill_matmul_backend(8192) == "pallas"

                tokens_to_check = (
                    (
                        (8, 8),
                        (160, 160),
                        (320, 320),
                        (384, 320),
                        (1024, 320),
                        (4096, 320),
                    )
                    if mode == "auto"
                    else (
                        (
                            (1, 1),
                            (8, 8),
                            (16, 16),
                            (96, 96),
                            (160, 160),
                            (192, 192),
                            (256, 256),
                            (320, 320),
                        )
                        if mode == "pallas"
                        else ((8, 8), (320, 320))
                    )
                )
                if sync_tp_scale:
                    tokens_to_check = ((8, 8), (320, 320))
                for tokens, seqs in tokens_to_check:
                    inp = ModelInputs(
                        input_ids=jax.ShapeDtypeStruct(
                            (tokens,), jnp.int32, sharding=rep
                        ),
                        positions=jax.ShapeDtypeStruct(
                            (tokens,), jnp.int32, sharding=rep
                        ),
                        logits_indices=jax.ShapeDtypeStruct(
                            (seqs,), jnp.int32, sharding=rep
                        ),
                        attention=AttentionMetadata(
                            jax.ShapeDtypeStruct((seqs,), jnp.int32, sharding=rep),
                            (
                                jax.ShapeDtypeStruct(
                                    (seqs * 9,), jnp.int32, sharding=rep
                                ),
                            ),
                            jax.ShapeDtypeStruct((seqs + 1,), jnp.int32, sharding=rep),
                            jax.ShapeDtypeStruct((3,), jnp.int32, sharding=rep),
                        ),
                    )
                    exported = export.export(
                        jax.jit(model.hidden_states, donate_argnums=(1,)),
                        platforms=["tpu"],
                    )(params, caches, inp)
                    mlir_txt = exported.mlir_module()
                    assert "tpu_custom_call" in mlir_txt
                    assert "func.func private @_run(" not in mlir_txt
                    if tokens <= 320 and (mode == "xla" or sync_tp_scale):
                        assert f"quantize_fp8_with_absmax_{tokens}_2560" in mlir_txt
                        assert (
                            f"quantize_fp8_with_absmax_{tokens}_12800" not in mlir_txt
                        )
                    else:
                        assert "quantize_fp8_with_absmax_" not in mlir_txt
                    if mode == "xla" or sync_tp_scale:
                        if mode == "xla":
                            assert "fp8_w8a8_matmul_" not in mlir_txt
                        assert "fp8_w8a8_async_ar_" not in mlir_txt
                        assert "stablehlo.all_reduce" in mlir_txt
                    elif mode in ("auto", "pallas") and tokens <= 320:
                        padded_b = max(8, ((tokens + 7) // 8) * 8)
                        o_blk = 640 if padded_b <= 192 else 1280
                        if padded_b <= 96:
                            assert (
                                f"fp8_w8a8_async_ar_{padded_b}_{o_blk}_4096_b3_add_norm_q"
                                in mlir_txt
                            )
                            assert (
                                f"fp8_w8a8_async_ar_{padded_b}_512_12800_b3_add_norm_q"
                                in mlir_txt
                            )
                            assert (
                                'kernel_name = "fused_add_rms_norm_fp8_quant_'
                                not in mlir_txt
                            )
                        else:
                            assert (
                                f'kernel_name = "fp8_w8a8_async_ar_{padded_b}_{o_blk}_4096_b3"'
                                in mlir_txt
                            )
                            assert (
                                f'kernel_name = "fused_add_rms_norm_fp8_quant_{padded_b}_5120"'
                                in mlir_txt
                            )
                        assert (
                            f"fp8_qkv_norm_rope_pack_{padded_b}_1024_5120_b3"
                            in mlir_txt
                        )
                        assert 'kernel_name = "qkv_norm_rope_pack_' not in mlir_txt
                        assert f"fp8_w8a8_matmul_{padded_b}_" not in mlir_txt
                        assert (
                            f'kernel_name = "fp8_w8a8_async_ar_{padded_b}_512_12800_b3"'
                            in mlir_txt
                        )
                        assert mlir_txt.count('kernel_name = "rms_norm_fp8_quant_') <= 1
                        assert "quantize_fp8_with_absmax_" not in mlir_txt
                        gu_blk = 1280 if padded_b >= 288 else 640
                        gu_suffix = "" if padded_b >= 288 else "_b3"
                        assert (
                            f"fp8_gate_up_swiglu_quant_{padded_b}_{gu_blk}_5120{gu_suffix}"
                            in mlir_txt
                        )
                        scoped_vmem_re = re.compile(r"size\\22:\s*([0-9]+)")
                        custom_calls = [
                            line
                            for line in mlir_txt.splitlines()
                            if "tpu_custom_call" in line
                        ]
                        sizes = [
                            int(m.group(1))
                            for line in custom_calls
                            if f'kernel_name = "fp8_gate_up_swiglu_quant_{padded_b}_'
                            in line
                            and (m := scoped_vmem_re.search(line))
                        ]
                        assert sizes and all(size <= 46 * 1024**2 for size in sizes)
                        assert "stablehlo.all_reduce" not in mlir_txt
                    elif mode == "auto" and tokens == 384:
                        assert "fp8_w8a8_async_ar_" not in mlir_txt
                        assert "stablehlo.all_reduce" in mlir_txt
                    elif mode == "auto" and tokens == 1024:
                        assert "fp8_gate_up_swiglu_" not in mlir_txt
                        assert "fp8_w8a8_matmul_" not in mlir_txt
                    elif mode == "auto" and tokens == 4096:
                        assert "fp8_gate_up_swiglu_1024_1280_5120" in mlir_txt
                        assert "fp8_w8a8_matmul_1024_1280_5120" in mlir_txt
                        assert "fp8_w8a8_async_rs_1024_1280_4096" in mlir_txt
                        assert "fp8_w8a8_async_rs_1024_2560_2560" in mlir_txt
                        assert "fused_add2_rms_norm_fp8_quant_256_5120" in mlir_txt
                        assert "stablehlo.reduce_scatter" not in mlir_txt

    def test_decode_matmul_modes_tp2_vs_tp1_parity_and_zero_pmax(
        self, tmp_path
    ) -> None:
        import functools as _ft

        from resin.backend.tpu.kernels import ragged_paged_attention
        from resin_models_tpu.qwen3.model import DecodeMatmulMode

        devices = jax.devices("cpu")
        if len(devices) < 2:
            pytest.skip("needs 2 host devices")  # ty: ignore[too-many-positional-arguments]

        hd128_dir = tmp_path / "qwen3-decode-modes"
        hd128_dir.mkdir()
        values = tiny_qwen3_config()
        values.update(
            {
                "head_dim": 128,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "torch_dtype": "bfloat16",
                "dtype": "bfloat16",
            }
        )
        torch.manual_seed(29)
        hd_model = (
            transformers.Qwen3ForCausalLM(transformers.Qwen3Config.from_dict(values))
            .to(torch.bfloat16)
            .eval()
        )
        hd_model.save_pretrained(hd128_dir)

        def _run_mode(
            tp: int, mode: DecodeMatmulMode, *, async_ar: bool = True
        ) -> list[float]:
            mesh = make_mesh(tp, devices)
            m, p = load_model(
                hd128_dir,
                mesh,
                page_tokens=8,
                quantization="fp8",
                kv_dtype=jnp.float8_e4m3fn,
            )
            m.decode_matmul_mode = mode
            m.decode_async_all_reduce = async_ar
            m._force_fused_qkv_pack_interpret = True
            m._force_decode_pallas_interpret = mode in ("auto", "pallas")
            m.impl = _ft.partial(
                ragged_paged_attention,
                d_block_sizes=(1, 8, 1, 8),
                m_block_sizes=(4, 8, 4, 8),
                interpret=True,
            )
            r = TpuRunner(
                m,
                p,
                mesh=mesh,
                max_seq_len=32,
                max_num_seqs=2,
                max_batch_tokens=16,
                buckets=ShapeBuckets(decode_seqs=(8,), prefill_tokens=(16,)),
                cache_slab_capacity=32,
            )
            if tp == 2:
                from resin.backend.tpu.buckets import Bucket
                from resin.backend.tpu.metadata import empty_inputs

                dec_inp = r._put(empty_inputs(Bucket(8, 8), r.pages_per_seq))
                dec_jaxpr_txt = str(
                    jax.make_jaxpr(m.hidden_states)(p, r._arena.caches, dec_inp)
                )
                assert "pmax" not in dec_jaxpr_txt
                if mode in ("auto", "pallas") and async_ar:
                    assert "psum" not in dec_jaxpr_txt
            with closing(
                Engine(
                    r,
                    max_running_requests=2,
                    context_length=32,
                    scheduler_config=SchedulerConfig(max_batch_tokens=16),
                    enable_metrics=False,
                )
            ) as eng:
                lease = eng.submit(
                    PROMPTS[0],
                    sampling_params=SamplingParams(
                        temperature=0.0, max_output_tokens=3, logprobs=True
                    ),
                )
                evs = []
                while eng.has_work():
                    evs.extend(eng.step())
                del lease
            assert r.compilations_after_warmup == 0
            return [ev.logprobs.logprob for ev in evs if ev.logprobs is not None]

        tp1_ref = _run_mode(1, "pallas")
        tp2_psum_lps = _run_mode(2, "pallas", async_ar=False)
        tp2_async_lps = _run_mode(2, "pallas", async_ar=True)
        np.testing.assert_array_equal(tp2_async_lps, tp2_psum_lps)
        for lps in (tp2_async_lps, _run_mode(2, "xla")):
            np.testing.assert_allclose(lps, tp1_ref, rtol=2e-2, atol=5e-2)

        # Direct full-vocab logit KL budget (<= 0.002) and greedy top-1 parity
        # across unaligned (1) and aligned (8, 16) decode buckets on TP=2.
        from resin.backend.tpu.metadata import AttentionMetadata, ModelInputs

        mesh2 = make_mesh(2, devices)
        m_fused, p_fused = load_model(
            hd128_dir,
            mesh2,
            page_tokens=8,
            quantization="fp8",
            kv_dtype=jnp.float8_e4m3fn,
        )
        m_fused.decode_matmul_mode = "pallas"
        m_fused.decode_async_all_reduce = True
        m_fused._force_fused_qkv_pack_interpret = True
        m_fused._force_decode_pallas_interpret = True
        m_fused.impl = _ft.partial(
            ragged_paged_attention,
            d_block_sizes=(1, 8, 1, 8),
            m_block_sizes=(4, 8, 4, 8),
            interpret=True,
        )

        m_xla, p_xla = load_model(
            hd128_dir,
            mesh2,
            page_tokens=8,
            quantization="fp8",
            kv_dtype=jnp.float8_e4m3fn,
        )
        m_xla.decode_matmul_mode = "xla"
        m_xla.decode_async_all_reduce = False
        m_xla._force_fused_qkv_pack_interpret = True
        m_xla.impl = m_fused.impl

        from resin.backend.tpu.arena import KV_PARTITION, KvCacheSpec

        spec = KvCacheSpec(
            values["num_hidden_layers"],
            values["num_key_value_heads"],
            128,
            8,
            jnp.float8_e4m3fn,
        )
        cache_sh = jax.sharding.NamedSharding(mesh2, KV_PARTITION)
        rep_sh = jax.sharding.NamedSharding(mesh2, jax.sharding.PartitionSpec())
        pps = spec.pages_per_seq(32)
        caches_f = (
            tuple(
                jnp.zeros(
                    (64, *spec.page_shape(2)), dtype=jnp.float8_e4m3fn, device=cache_sh
                )
                for _ in range(spec.layers)
            ),
        )
        caches_x = (
            tuple(
                jnp.zeros(
                    (64, *spec.page_shape(2)), dtype=jnp.float8_e4m3fn, device=cache_sh
                )
                for _ in range(spec.layers)
            ),
        )
        rng = np.random.default_rng(20261125)
        for bsz in (1, 8, 16):
            ids = jax.device_put(
                jnp.asarray(
                    rng.integers(0, values["vocab_size"], size=(bsz,), dtype=np.int32)
                ),
                rep_sh,
            )
            pos = jax.device_put(jnp.zeros((bsz,), dtype=jnp.int32), rep_sh)
            lidx = jax.device_put(jnp.arange(bsz, dtype=jnp.int32), rep_sh)
            kv_lens = jax.device_put(jnp.ones((bsz,), dtype=jnp.int32), rep_sh)
            pages_np = np.zeros((bsz * pps,), dtype=np.int32)
            pages_np[::pps] = np.arange(1, bsz + 1, dtype=np.int32)
            pages = jax.device_put(jnp.asarray(pages_np), rep_sh)
            cu_q = jax.device_put(jnp.arange(bsz + 1, dtype=jnp.int32), rep_sh)
            dist = jax.device_put(jnp.array([bsz, bsz, bsz], dtype=jnp.int32), rep_sh)
            inp = ModelInputs(
                input_ids=ids,
                positions=pos,
                logits_indices=lidx,
                attention=AttentionMetadata(kv_lens, (pages,), cu_q, dist),
            )
            hs_f, _ = m_fused.hidden_states(p_fused, caches_f, inp)
            logits_f = np.asarray(m_fused.logits(p_fused, hs_f), dtype=np.float32)
            hs_x, _ = m_xla.hidden_states(p_xla, caches_x, inp)
            logits_x = np.asarray(m_xla.logits(p_xla, hs_x), dtype=np.float32)

            logp_x = np.asarray(jax.nn.log_softmax(logits_x, axis=-1))
            logp_f = np.asarray(jax.nn.log_softmax(logits_f, axis=-1))
            kl = float(np.mean(np.sum(np.exp(logp_x) * (logp_x - logp_f), axis=-1)))
            assert kl <= 0.002, f"bucket={bsz} mean KL {kl:.6f} > 0.002"
            assert float(np.max(np.abs(logits_f - logits_x))) <= 0.05
            part_x = np.partition(logits_x, -2, axis=-1)
            clear_margin = (part_x[:, -1] - part_x[:, -2]) >= 0.05
            if np.any(clear_margin):
                top1_agree = float(
                    np.mean(
                        logits_f[clear_margin].argmax(axis=-1)
                        == logits_x[clear_margin].argmax(axis=-1)
                    )
                )
                assert top1_agree >= 0.98, f"bucket={bsz} top1_agree={top1_agree:.4f}"

    def test_logits_track_the_reference(self, checkpoint) -> None:
        directory, reference = checkpoint
        runner, _ = _runner(directory, 2, quantization="fp8")
        prompt = PROMPTS[0]
        with closing(_engine(runner)) as engine:
            engine.submit(
                prompt,
                sampling_params=SamplingParams(
                    temperature=0.0, max_output_tokens=1, logprobs=True
                ),
            )
            events = []
            while engine.has_work():
                events.extend(engine.step())
        assert runner.compilations_after_warmup == 0
        logits = _reference_logits(reference, prompt)[-1]
        expected = logits - np.log(np.exp(logits).sum())
        assert events[0].logprobs is not None
        assert events[0].token_id == int(np.argmax(logits))
        assert events[0].logprobs.logprob == pytest.approx(
            expected[events[0].token_id], abs=0.1
        )

    def test_default_cache_is_fp8_and_generates_without_recompiling(
        self, checkpoint
    ) -> None:
        directory, _ = checkpoint
        runner, _ = _runner(directory, quantization="fp8", kv_dtype=None)
        assert runner.benchmark_metadata["kv_cache_dtype"] == "float8_e4m3fn"
        with closing(_engine(runner)) as engine:
            outputs = _generate(engine, PROMPTS, max_output_tokens=4)
        assert [len(tokens) for tokens in outputs] == [4, 4, 4]
        assert runner.compilations_after_warmup == 0


class TestCheckpointValidation:
    def _copy(self, source: Path, target: Path, drop: str | None = None) -> Path:
        tensors = safetensors_torch.load_file(source / "model.safetensors")
        if drop is not None:
            del tensors[drop]
        safetensors_torch.save_file(tensors, target / "model.safetensors")
        (target / "config.json").write_text((source / "config.json").read_text())
        return target

    def test_missing_tensor_is_named(self, checkpoint, tmp_path) -> None:
        directory, _ = checkpoint
        name = "model.layers.1.self_attn.q_norm.weight"
        broken = self._copy(directory, tmp_path, drop=name)
        with pytest.raises(KeyError, match=name):
            load_model(broken, make_mesh(1, jax.devices("cpu")), quantization="none")

    def test_wrong_shape_is_rejected(self, checkpoint, tmp_path) -> None:
        directory, _ = checkpoint
        config = json.loads((directory / "config.json").read_text())
        config["num_attention_heads"] = 8
        broken = self._copy(directory, tmp_path)
        (broken / "config.json").write_text(json.dumps(config))
        with pytest.raises(ValueError, match="q_proj.*shape"):
            load_model(broken, make_mesh(1, jax.devices("cpu")), quantization="none")

    def test_unknown_quantization_is_rejected(self, checkpoint) -> None:
        directory, _ = checkpoint
        with pytest.raises(ValueError, match="quantization"):
            load_model(
                directory,
                make_mesh(1, jax.devices("cpu")),
                quantization="int4",  # ty: ignore[invalid-argument-type]
            )

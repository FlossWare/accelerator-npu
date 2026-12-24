#!/usr/bin/env python3
"""Conformance suite for the Intel NPU backend (issue #30).

Runs the shared backend-conformance mixin against
:class:`~accelerator_npu.OpenVinoNpuBackend` with a stub pipeline -- no
OpenVINO, no NPU, no hardware required (CI-safe).  Hardware execution
tests live in ``test_npu_hardware.py`` and are skipped unless the machine
has a real NPU (``ACCELERATOR_NPU_HARDWARE=1``).

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import os
import pathlib
import sys
import types
import unittest
import unittest.mock

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
# The accelerator contracts package: installed via pyproject dependency in
# CI; on the laptop, PYTHONPATH may point at a source checkout.
try:
    from accelerator.testing import BackendConformanceMixin
except ImportError:  # pragma: no cover - laptop/source-checkout path
    sys.path.insert(0, os.environ.get(
        'ACCELERATOR_SRC',
        str(pathlib.Path.home()
            / 'Development/github/FlossWare/accelerator')))
    from accelerator.testing import BackendConformanceMixin

from accelerator import ErrorKind, ExecutionError, FinishReason, \
    InferenceRequest
from accelerator_npu import NpuConfig, OpenVinoNpuBackend


class StubTokenizer:
    """Whitespace tokenizer shaped like GenAI's (encode().input_ids.data)."""

    def encode(self, text: str):
        tokens = text.split()
        return types.SimpleNamespace(
            input_ids=types.SimpleNamespace(data=tokens, size=len(tokens)))


class StubPipeline:
    """Deterministic stand-in for genai.LLMPipeline on NPU."""

    def __init__(self, text: str = 'stub npu output', fail: bool = False):
        self.text = text
        self.fail = fail
        self.calls = []

    def generate(self, prompt, max_new_tokens, do_sample=False):
        self.calls.append(dict(prompt=prompt, max_new_tokens=max_new_tokens,
                               do_sample=do_sample))
        if self.fail:
            raise RuntimeError('stub NPU failure')
        return self.text

    def get_tokenizer(self):
        return StubTokenizer()


def make_backend(**backend_kwargs) -> OpenVinoNpuBackend:
    """Fresh stub-backed NPU backend; prompt 'p p p' = 3 tokens."""
    defaults = dict(
        model_name='qwen3-0.6b-int4',
        config=NpuConfig(max_prompt_len=64, min_response_len=64),
        pipeline_factory=lambda props: StubPipeline(text='stub npu output'),
        token_counter=lambda text: len(text.split()),
    )
    defaults.update(backend_kwargs)
    return OpenVinoNpuBackend(**defaults)


def req(**overrides) -> InferenceRequest:
    base = dict(request_id='r1', model='qwen3-0.6b-int4',
                prompt='hello world', max_new_tokens=8)
    base.update(overrides)
    return InferenceRequest(**base)


class NpuBackendConformance(BackendConformanceMixin, unittest.TestCase):
    """The shared contract suite against the stubbed NPU backend."""

    def make_backend(self) -> OpenVinoNpuBackend:
        return make_backend()

    def make_valid_request(self, backend, **overrides) -> InferenceRequest:
        return req(**overrides)

    # -- NPU-specific contract behaviour ---------------------------------------

    def test_kv_window_violation_refused_at_admission_with_reason(self):
        """prompt + max_new_tokens beyond the window must be refused with
        the exact numbers -- the NPU would silently truncate otherwise."""
        backend = make_backend()   # window = 64 + 64 = 128
        with self.assertRaises(ExecutionError) as ctx:
            backend.supports(req(prompt=' '.join(['w'] * 64),
                                 max_new_tokens=65))   # 64 + 65 = 129 > 128
        self.assertIn('128', str(ctx.exception))
        self.assertIn('KV window', str(ctx.exception))
        self.assertEqual(ctx.exception.kind, ErrorKind.INVALID_REQUEST)

    def test_prompt_longer_than_max_prompt_len_refused(self):
        backend = make_backend()
        with self.assertRaises(ExecutionError):
            backend.supports(req(prompt=' '.join(['w'] * 65)))

    def test_within_window_request_is_supported(self):
        backend = make_backend()
        self.assertTrue(backend.supports(req(prompt='a b c',
                                             max_new_tokens=8)))

    def test_finish_reason_max_tokens_is_truthful(self):
        stub = StubPipeline(text='a b c d e f g h')     # 8 tokens == max
        backend = make_backend(pipeline_factory=lambda props: stub)
        result = backend.execute(req(max_new_tokens=8))
        self.assertIs(result.finish_reason, FinishReason.MAX_TOKENS)
        self.assertEqual(result.generated_tokens, 8)

    def test_finish_reason_end_turn_when_short_of_max(self):
        stub = StubPipeline(text='done')                # 1 token < 8
        backend = make_backend(pipeline_factory=lambda props: stub)
        result = backend.execute(req(max_new_tokens=8))
        self.assertIs(result.finish_reason, FinishReason.END_TURN)

    def test_result_reports_npu_execution_and_window(self):
        backend = make_backend()
        result = backend.execute(req())
        self.assertEqual(result.backend, 'openvino-npu')
        self.assertEqual(result.device, 'NPU')          # only truth
        self.assertEqual(result.details['kv_capacity'], 128)

    def test_npuw_props_reach_the_pipeline_factory(self):
        seen = {}

        def factory(props):
            seen.update(props)
            return StubPipeline()

        backend = make_backend(pipeline_factory=factory,
                               config=NpuConfig(max_prompt_len=32,
                                                min_response_len=64,
                                                generate_hint='BEST_PERF',
                                                cache_dir='/tmp/npuw-cache'))
        backend.execute(req())   # pipeline creation is lazy: first execute
        self.assertEqual(seen['MAX_PROMPT_LEN'], 32)
        self.assertEqual(seen['MIN_RESPONSE_LEN'], 64)
        self.assertEqual(seen['GENERATE_HINT'], 'BEST_PERF')
        self.assertEqual(seen['CACHE_DIR'], '/tmp/npuw-cache')

    def test_capabilities_expose_kv_capacity(self):
        caps = make_backend().capabilities()
        self.assertEqual(caps.extra['kv_capacity'], 128)
        self.assertEqual(caps.devices, frozenset({'NPU'}))
        self.assertFalse(caps.supports_streaming)
        self.assertFalse(caps.supports_cancellation)

    def test_warm_up_loads_pipeline_and_tokenizer_eagerly(self):
        loads = []

        class RecordingPipe(StubPipeline):
            pass

        def factory(props):
            loads.append(props)
            pipe = RecordingPipe()
            pipe.tokenizer_calls = 0
            orig = pipe.get_tokenizer
            def counting():
                pipe.tokenizer_calls += 1
                return orig()
            pipe.get_tokenizer = counting
            return pipe

        backend = make_backend(pipeline_factory=factory)
        self.assertEqual(loads, [])          # lazy: nothing loaded yet
        backend.warm_up()
        self.assertEqual(len(loads), 1)      # pipeline loaded exactly once
        pipe = backend._pipeline
        self.assertEqual(pipe.tokenizer_calls, 1)
        backend.warm_up()                    # idempotent
        self.assertEqual(len(loads), 1)


class LoadNpuPipelineTests(unittest.TestCase):
    """The module-level pipeline constructor: single source of truth for
    the backend class and serving stacks.  Tested against a fake
    openvino_genai module -- no hardware."""

    def test_loads_llmpipeline_with_npuw_props(self):
        import sys
        import types

        calls = {}
        fake = types.ModuleType('openvino_genai')
        fake.LLMPipeline = lambda model_dir, device, **props: (
            calls.update(model_dir=model_dir, device=device, props=props)
            or object())
        with unittest.mock.patch.dict(sys.modules, {'openvino_genai': fake}):
            from accelerator_npu.backend import load_npu_pipeline
            pipe = load_npu_pipeline('/models/qwen3-0.6b-int4',
                                     dict(MAX_PROMPT_LEN=64,
                                          MIN_RESPONSE_LEN=64,
                                          GENERATE_HINT='BEST_PERF'))
        self.assertEqual(calls['model_dir'], '/models/qwen3-0.6b-int4')
        self.assertEqual(calls['device'], 'NPU')
        self.assertEqual(calls['props'],
                         dict(MAX_PROMPT_LEN=64, MIN_RESPONSE_LEN=64,
                              GENERATE_HINT='BEST_PERF'))

    def test_backend_uses_the_module_loader(self):
        """The backend class must construct through load_npu_pipeline so
        there is exactly one loader."""
        import sys
        import types

        calls = []

        class FakePipe:
            def get_tokenizer(self):
                return StubTokenizer()

        fake = types.ModuleType('openvino_genai')
        fake.LLMPipeline = lambda model_dir, device, **props: (
            calls.append((model_dir, device, props)) or FakePipe())
        with unittest.mock.patch.dict(sys.modules, {'openvino_genai': fake}):
            from accelerator_npu import OpenVinoNpuBackend
            backend = OpenVinoNpuBackend(model_dir='/m', model_name='m',
                                         config=NpuConfig(max_prompt_len=32))
            backend.warm_up()
        self.assertEqual(calls, [('/m', 'NPU',
                                  dict(MAX_PROMPT_LEN=32,
                                       MIN_RESPONSE_LEN=64,
                                       GENERATE_HINT='BEST_PERF'))])

    def test_device_demand_mismatch_returns_false_not_raise(self):
        backend = make_backend()
        self.assertFalse(backend.supports(req(metadata={'device': 'GPU'})))


if __name__ == '__main__':
    unittest.main(verbosity=2)

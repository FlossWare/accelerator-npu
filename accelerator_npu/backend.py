"""Intel NPU inference backend for the FlossWare accelerator contracts
(thinkpad-p1-gen8 issue #30).

Executes OpenVINO GenAI ``LLMPipeline`` on the NPU via NPUW, wrapping the
behaviour measured and documented in the ThinkPad P1 Gen 8 project:

* **NPUW runtime properties** (``MAX_PROMPT_LEN``, ``MIN_RESPONSE_LEN``,
  ``GENERATE_HINT``, ``CACHE_DIR``) come from
  `docs/npuw-tuning.md <docs/npuw-tuning.md>`__ (45 tok/s decode, ~190 ms
  TTFT with BEST_PERF + mpl=64).
* **The KV window is ``MAX_PROMPT_LEN + MIN_RESPONSE_LEN`` tokens, prompt
  and generated combined.**  Exceeding it *silently truncates* generation
  (prefix-exact, no error) -- see
  `docs/npu-early-stop-investigation.md
  <docs/npu-early-stop-investigation.md>`__.  This backend refuses such
  requests at admission (``supports()`` raises with the exact numbers)
  instead of letting the NPU truncate quietly, and reports ``LENGTH`` when
  a completed generation sits at the window boundary.
* **Mandatory environment quirk:** the NPU compiler type must be
  ``IE_NPU_COMPILER_TYPE=PLUGIN`` on platform 3720 (see
  `docs/driver-compiler.md <docs/driver-compiler.md>`__); the caller sets
  it (see ``scripts/env.sh`` in thinkpad-p1-gen8), this backend only
  reports readiness, it does not mutate the environment.

Contract obligations (accelerator docs/contracts.md): truthful results,
no silent fallback, failure isolation.  The finish-reason mapping below is
conservative and documented -- GenAI's ``generate()`` returns text only,
so termination is inferred from token counts, never guessed.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass

from accelerator import (BackendCapabilities, ErrorKind, ExecutionError,
                         FinishReason, InferenceBackend, InferenceRequest,
                         InferenceResult, UnsupportedModelError)

#: Intel NPU on the ThinkPad P1 Gen 8 (Core Ultra 7 265H, platform 3720).
NPU_PCI_ID = '8086:7d1d'


def load_npu_pipeline(model_dir: str, npw_props: dict):
    """Create the real OpenVINO GenAI NPUW pipeline (lazy runtime import).

    Module-level single source of truth for pipeline construction: the
    backend class and serving stacks that pre-build pipelines share this
    one path.  ``npw_props`` are the NPUW runtime properties
    (MAX_PROMPT_LEN, MIN_RESPONSE_LEN, GENERATE_HINT, optional CACHE_DIR).
    """
    import openvino_genai as genai   # lazy: hardware + big import
    return genai.LLMPipeline(model_dir, device='NPU', **npw_props)


@dataclass(frozen=True)
class NpuConfig:
    """NPUW pipeline configuration (defaults = the measured optimum)."""

    max_prompt_len: int = 64
    min_response_len: int = 64
    generate_hint: str = 'BEST_PERF'
    cache_dir: str | None = None


class OpenVinoNpuBackend(InferenceBackend):
    """OpenVINO GenAI NPUW execution behind the accelerator contracts.

    ``pipeline_factory`` and ``token_counter`` are injection points for the
    stub-based conformance tests (mirroring the serving prototype's
    ``Worker`` hooks): production callers omit them and the real
    ``openvino_genai.LLMPipeline`` is created lazily on first execute.

    ``device_ready`` is exposed as an attribute so tests can rehearse the
    no-silent-fallback rule; production readiness comes from
    :class:`~accelerator_npu.devices.NpuDeviceProvider`.
    """

    name = 'openvino-npu'

    def __init__(self, model_dir: str | None = None,
                 model_name: str | None = None,
                 config: NpuConfig | None = None,
                 *, pipeline_factory=None, token_counter=None):
        self._model_dir = model_dir or self._default_model_dir()
        self._model_name = model_name or os.path.basename(
            os.path.normpath(self._model_dir))
        self.config = config or NpuConfig(
            cache_dir=os.environ.get('NPUW_CACHE_DIR'))
        # kv capacity: GenAI reads the configured (unaligned) values back
        # from the compiled model, so this is the exact prompt+generated
        # stop boundary (thinkpad-p1-gen8 #13).
        self.kv_capacity = (self.config.max_prompt_len
                            + self.config.min_response_len)
        self._pipeline_factory = pipeline_factory
        self._token_counter = token_counter
        self._pipeline = None
        self._tokenizer = None
        # Behaviour knobs for the conformance suite (mirroring the fakes):
        # production readiness comes from NpuDeviceProvider; production
        # failures come from the runtime itself.
        self.device_ready = True
        self.fail_on_prompt: str | None = None
        self.execution_count = 0
        self.failure_count = 0

    @staticmethod
    def _default_model_dir() -> str:
        ai_root = os.environ.get('FLOSSWARE_AI_ROOT',
                                 os.path.expanduser('~/AI'))
        return os.environ.get('NPU_MODEL_DIR',
                              f'{ai_root}/models/openvino/qwen3-0.6b-int4')

    # -- InferenceBackend -----------------------------------------------------

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend=self.name,
            models=frozenset({self._model_name}),
            devices=frozenset({'NPU'}),
            max_new_tokens_min=1,
            max_new_tokens_max=self.config.min_response_len,
            supports_streaming=False,
            supports_cancellation=False,   # GenAI generate() is uninterruptible
            max_concurrency=1,
            extra={'kv_capacity': self.kv_capacity},
        )

    def supports(self, request: InferenceRequest) -> bool:
        caps = self.capabilities()
        if request.model not in caps.models:
            return False
        requested_device = request.metadata.get('device')
        if requested_device is not None and requested_device != 'NPU':
            return False
        # Model matches: fail fast at admission with the exact constraint.
        prompt_tokens = self.count_tokens(request.prompt)
        if prompt_tokens > self.config.max_prompt_len:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST,
                f'prompt is {prompt_tokens} tokens; NPUW MAX_PROMPT_LEN is '
                f'{self.config.max_prompt_len}')
        if prompt_tokens + request.max_new_tokens > self.kv_capacity:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST,
                f'prompt ({prompt_tokens}) + max_new_tokens '
                f'({request.max_new_tokens}) exceeds the NPUW KV window '
                f'({self.kv_capacity}); generation would be silently '
                f'truncated -- raise MIN_RESPONSE_LEN or lower max_new_tokens')
        return True

    def execute(self, request: InferenceRequest) -> InferenceResult:
        caps = self.capabilities()
        if request.model not in caps.models:
            raise UnsupportedModelError(request.model, self.name)
        if not self.device_ready:
            # The no-silent-fallback rule: never execute on CPU/GPU in
            # place of the NPU the caller asked for.
            raise ExecutionError(ErrorKind.DEVICE_UNAVAILABLE,
                                 'NPU is not ready')
        t0 = time.monotonic()
        pipe = self._get_pipeline()
        self.execution_count += 1
        try:
            if (self.fail_on_prompt is not None
                    and self.fail_on_prompt in request.prompt):
                self.failure_count += 1
                raise ExecutionError(ErrorKind.BACKEND_FAILURE,
                                     f'failure injected for prompt '
                                     f'{request.prompt!r}')
            text = pipe.generate(request.prompt,
                                 max_new_tokens=request.max_new_tokens,
                                 do_sample=False)
            # VLMPipeline-style results would carry .texts; NPUW returns
            # a plain string.  Handle both so multimodal reuse can't break
            # result shape.
            if getattr(text, 'texts', None):
                text = text.texts[0]
        except ExecutionError:
            raise
        except Exception as e:  # noqa: BLE001 - isolation, next request lives
            self.failure_count += 1
            raise ExecutionError(ErrorKind.BACKEND_FAILURE,
                                 f'{type(e).__name__}: {e}') from e
        return self._build_result(request, text, t0)

    # -- internals -------------------------------------------------------------

    def count_tokens(self, text: str) -> int:
        if self._token_counter is not None:
            return self._token_counter(text)
        tokenizer = self._get_tokenizer()
        data = tokenizer.encode(text).input_ids.data
        # ov.Tensor.data is a numpy ndarray (.size = element count); plain
        # sequences (test stubs) fall back to len().
        size = getattr(data, 'size', None)
        return int(size) if size is not None else len(data)

    def _get_pipeline(self):
        if self._pipeline is None:
            self._pipeline = (self._pipeline_factory(self._npw_props())
                              if self._pipeline_factory is not None
                              else self._load_real_pipeline())
        return self._pipeline

    def _get_tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = self._get_pipeline().get_tokenizer()
        return self._tokenizer

    def _npw_props(self) -> dict:
        props = dict(MAX_PROMPT_LEN=self.config.max_prompt_len,
                     MIN_RESPONSE_LEN=self.config.min_response_len,
                     GENERATE_HINT=self.config.generate_hint)
        if self.config.cache_dir:
            props['CACHE_DIR'] = self.config.cache_dir
        return props

    def warm_up(self) -> None:
        """Load the pipeline and tokenizer eagerly.

        Serving stacks call this at startup so a bad model directory or
        broken runtime fails fast (and startup time is measurable) instead
        of surfacing on the first request.
        """
        self._get_pipeline()
        self._get_tokenizer()

    def _load_real_pipeline(self):
        return load_npu_pipeline(self._model_dir, self._npw_props())

    def _build_result(self, request: InferenceRequest, text: str,
                      t0: float) -> InferenceResult:
        prompt_tokens = self.count_tokens(request.prompt)
        generated_tokens = self.count_tokens(text)
        # GenAI's generate() returns text only, so termination is inferred
        # from counts -- conservatively and in this order:
        if (generated_tokens < request.max_new_tokens
                and prompt_tokens + generated_tokens >= self.kv_capacity):
            finish = FinishReason.LENGTH      # the NPU window boundary
        elif generated_tokens >= request.max_new_tokens:
            finish = FinishReason.MAX_TOKENS
        else:
            finish = FinishReason.END_TURN
        return InferenceResult(
            request_id=request.request_id,
            text=text,
            generated_tokens=generated_tokens,
            finish_reason=finish,
            backend=self.name,
            device='NPU',
            prompt_tokens=prompt_tokens,
            execution_s=round(time.monotonic() - t0, 6),
            details={'kv_capacity': self.kv_capacity},
        )

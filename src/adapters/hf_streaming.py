"""Token streaming and cooperative cancellation for transformers models.

``stream_generate`` runs ``model.generate`` with a ``TextIteratorStreamer`` so
text is yielded token-by-token instead of after the whole answer, and with a
``StoppingCriteria`` that ends generation at the next decoding step once
``stop`` is set (barge-in). Call it from a worker thread, e.g. through
``src.common.threaded_stream.iterate_in_thread``.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any


def stream_generate(
    model: Any,
    tokenizer: Any,
    inputs: Any,
    *,
    max_new_tokens: int,
    stop: threading.Event,
) -> Iterator[str]:
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

    class _StopWhenCancelled(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
            return torch.full(
                (input_ids.shape[0],), stop.is_set(), dtype=torch.bool, device=input_ids.device
            )

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    errors: list[BaseException] = []

    def generate() -> None:
        try:
            with torch.inference_mode():
                model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    streamer=streamer,
                    stopping_criteria=StoppingCriteriaList([_StopWhenCancelled()]),
                )
        except BaseException as error:  # noqa: BLE001 - surfaced to the consumer
            errors.append(error)
            streamer.end()  # unblock the iterator below

    thread = threading.Thread(target=generate, name="hf-generate", daemon=True)
    thread.start()
    for text in streamer:
        if stop.is_set():
            return  # generate() sees the stop flag at its next step and exits
        if text:
            yield text
    thread.join()
    if errors:
        raise errors[0]

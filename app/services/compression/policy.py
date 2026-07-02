from typing import Callable, Awaitable

import structlog

from app.services.compression.anchors import AnchorDetector
from app.services.compression.summarizer import CumulativeSummarizer

log = structlog.get_logger()


class CompressionPolicy:
    """Trim ConversationHistory to its window size after each turn.

    Algorithm (runs while len(_turns) > window_size):
    1. Pop oldest (user, assistant) pair from _turns.
    2. Run AnchorDetector on the user message.
    3. Anchor → promote both messages to history.anchors (kept verbatim forever).
    4. Non-anchor → hand to CumulativeSummarizer to fold into history.summary.

    append() is deliberately separate from this class: history.append() is a
    pure data op; this policy is the sole trimmer, called explicitly by the router.
    """

    def __init__(
        self,
        detector: AnchorDetector,
        summarizer: CumulativeSummarizer,
    ) -> None:
        self._detector = detector
        self._summarizer = summarizer

    async def apply(self, history) -> None:
        """Mutate *history* in-place. No-op if window is not over capacity."""
        if len(history._turns) <= history.window_size:
            return

        to_summarize: list[tuple[dict, dict]] = []

        while len(history._turns) > history.window_size:
            pair = history._turns.pop(0)
            user_msg, assistant_msg = pair
            match = self._detector.is_anchor(user_msg["content"])

            if match.is_anchor:
                history.anchors.append(pair)
                log.debug(
                    "turn_anchored",
                    matched_rules=match.matched_rules,
                    user_chars=len(user_msg["content"]),
                )
            else:
                to_summarize.append(pair)
                log.debug(
                    "turn_queued_for_summary",
                    user_chars=len(user_msg["content"]),
                )

        if to_summarize:
            history.summary = await self._summarizer.summarize(
                previous_summary=history.summary,
                evicted_pairs=to_summarize,
            )

        log.info(
            "compression_applied",
            anchored=len(history.anchors),
            summarized=len(to_summarize),
            turns_in_window=len(history._turns),
            summary_chars=len(history.summary),
        )


async def apply_compression(
    history,
    compression_model: str = "gpt-4o-mini",
    anchor_detection_mode: str = "heuristic",
) -> None:
    """Convenience wrapper — wires detector + summarizer + policy and runs once."""
    from app.services.llm_service import complete_messages

    async def _llm_fn(messages: list[dict]) -> str:
        return await complete_messages(messages, model=compression_model)

    detector = AnchorDetector(mode=anchor_detection_mode)
    summarizer = CumulativeSummarizer(llm_fn=_llm_fn)
    policy = CompressionPolicy(detector=detector, summarizer=summarizer)
    await policy.apply(history)

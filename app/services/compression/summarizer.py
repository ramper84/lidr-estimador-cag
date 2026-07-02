from typing import Callable, Awaitable

import structlog

log = structlog.get_logger()


class CumulativeSummarizer:
    """Fold evicted non-anchor turns into a single rolling summary string.

    On LLM failure, the previous summary is returned unchanged — losing one
    compression pass is safer than wiping committed context.
    """

    def __init__(
        self,
        llm_fn: Callable[[list[dict]], Awaitable[str]],
    ) -> None:
        self._llm = llm_fn

    async def summarize(
        self,
        previous_summary: str,
        evicted_pairs: list[tuple[dict, dict]],
    ) -> str:
        if not evicted_pairs:
            return previous_summary

        from app.prompts.loader import render_conversation_summary_prompt

        evicted_messages: list[dict] = []
        for user_msg, assistant_msg in evicted_pairs:
            evicted_messages.append(user_msg)
            evicted_messages.append(assistant_msg)

        try:
            system, user = render_conversation_summary_prompt(
                previous_summary=previous_summary,
                evicted_messages=evicted_messages,
            )
            result = await self._llm([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ])
            log.debug(
                "compression_summary_updated",
                evicted_pairs=len(evicted_pairs),
                summary_chars=len(result),
            )
            return result
        except Exception as exc:
            log.warning("compression_summary_failed", error=str(exc))
            return previous_summary

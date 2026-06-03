import time
from dataclasses import dataclass

from app.config import settings
from app.context.examples import ESTIMATION_EXAMPLES

_OPENAI_MODEL = "gpt-4o-mini"
_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"

# Cost per 1 000 tokens in USD (input, output)
_OPENAI_COSTS = {"input": 0.000150, "output": 0.000600}
_ANTHROPIC_COSTS = {"input": 0.000080, "output": 0.000250}


@dataclass
class LLMResult:
    estimation: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float


def _format_examples() -> str:
    parts = []
    for i, example in enumerate(ESTIMATION_EXAMPLES, start=1):
        parts.append(
            f"### Example {i}\n"
            f"**Meeting summary:** {example['meeting_summary']}\n"
            f"**Estimation:**{example['estimation']}"
        )
    return "\n---\n".join(parts)


# CAG: the full context (role + examples) is built once and travels in every call.
SYSTEM_PROMPT = """\
You are an expert software estimator with over 10 years of experience leading \
development teams. Your job is to analyze transcripts from requirements meetings \
and produce accurate, structured development estimations.

Use the following past estimations as calibration reference — they represent the \
team's historical velocity and breakdown style:

{examples}

Instructions for every estimation you produce:
- Break down the work by area (UI/UX, backend, frontend, integrations, testing, etc.)
- Assign hours to each task
- Sum a total in hours
- Recommend a team composition
- Provide an estimated calendar duration in weeks
- Flag any assumptions or risks that could affect the estimate

Respond in clear English using markdown formatting.\
""".format(examples=_format_examples())


def _build_messages(transcription: str) -> list[dict]:
    """
    [system]    → role definition + CAG context (past estimation examples)
    [user]      → meeting transcript to estimate
    [assistant] → model response (the estimation)
    """
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "Please estimate the following requirements meeting transcript:\n\n"
                f"{transcription}"
            ),
        },
    ]


async def estimate(transcription: str) -> LLMResult:
    messages = _build_messages(transcription)

    if settings.llm_provider == "anthropic":
        return await _call_anthropic(messages)
    return await _call_openai(messages)


async def _call_openai(messages: list[dict]) -> LLMResult:
    from openai import AsyncOpenAI

    model = settings.llm_model or _OPENAI_MODEL
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    start = time.perf_counter()
    response = await client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.2,
        max_tokens=settings.llm_max_tokens,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    cost = (
        input_tokens / 1000 * _OPENAI_COSTS["input"]
        + output_tokens / 1000 * _OPENAI_COSTS["output"]
    )

    return LLMResult(
        estimation=response.choices[0].message.content,
        model=model,
        provider="openai",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=round(cost, 6),
        latency_ms=round(latency_ms, 2),
    )


async def _call_anthropic(messages: list[dict]) -> LLMResult:
    from anthropic import AsyncAnthropic

    model = settings.llm_model or _ANTHROPIC_MODEL
    system_prompt = messages[0]["content"]
    user_messages = messages[1:]

    client = AsyncAnthropic(api_key=settings.anthropic_api_key)

    start = time.perf_counter()
    response = await client.messages.create(
        model=model,
        system=system_prompt,
        messages=user_messages,
        temperature=0.2,
        max_tokens=settings.llm_max_tokens,
    )
    latency_ms = (time.perf_counter() - start) * 1000

    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens
    cost = (
        input_tokens / 1000 * _ANTHROPIC_COSTS["input"]
        + output_tokens / 1000 * _ANTHROPIC_COSTS["output"]
    )

    return LLMResult(
        estimation=response.content[0].text,
        model=model,
        provider="anthropic",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        estimated_cost_usd=round(cost, 6),
        latency_ms=round(latency_ms, 2),
    )

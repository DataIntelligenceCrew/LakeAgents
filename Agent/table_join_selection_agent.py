"""Combined table-selection and join-column agent. Prompt text is loaded once."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

DEFAULT_PROMPT_FILE = "prompt/table_and_join_selection_prompt.txt"


@lru_cache(maxsize=4)
def load_table_join_instruction(prompt_file: str = DEFAULT_PROMPT_FILE) -> str:
    """Read the combined prompt from disk once and reuse the text."""
    project_root = Path(__file__).parent.parent
    prompt_path = project_root / prompt_file
    if not prompt_path.exists():
        prompt_path = Path(prompt_file)
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_file}")
    return prompt_path.read_text(encoding="utf-8")


def build_table_join_selection_agent(
    provider: Optional[str] = None,
    config: Optional[object] = None,
):
    """Build the combined table and join-column selection agent."""
    from google.adk.agents import Agent
    from google.adk.models.google_llm import Gemini
    from google.adk.models.lite_llm import LiteLlm
    from google.genai import types

    if config is not None:
        provider = config.get_provider("table_selection")
        retry_config = config.get_retry_config()
        model_name = config.get_model_name("table_selection", provider)
    else:
        provider = provider or "openai"
        retry_config = types.HttpRetryOptions(
            attempts=5,
            exp_base=7,
            initial_delay=1,
            http_status_codes=[429, 500, 503, 504],
        )
        if provider == "openai":
            model_name = "openai/gpt-4o-mini"
        elif provider == "xai":
            model_name = "xai/grok-4.6"
        elif provider == "anthropic":
            model_name = "anthropic/claude-opus-4-7"
        else:
            model_name = "gemini-2.5-flash-lite"

    if provider in {"openai", "xai", "anthropic"}:
        llm = LiteLlm(model=model_name)
    elif provider == "gemini":
        llm = Gemini(model=model_name, retry_options=retry_config)
    else:
        kwargs = {"model": model_name}
        if provider == "local":
            kwargs["api_base"] = (
                os.environ.get("OPENAI_API_BASE")
                or f"http://localhost:{os.environ.get('VLLM_PORT', '8080')}/v1"
            )
            kwargs["api_key"] = "not-needed"
        llm = LiteLlm(**kwargs)

    prompt_file = DEFAULT_PROMPT_FILE
    if config is not None and hasattr(config, "config"):
        prompt_file = (
            config.config.get("agents", {})
            .get("prompts", {})
            .get("table_and_join_selection", prompt_file)
        )
    instruction = load_table_join_instruction(prompt_file)

    generate_content_config = None
    if config is not None and hasattr(config, "get_temperature"):
        generate_content_config = types.GenerateContentConfig(
            temperature=config.get_temperature("table_selection")
        )

    return Agent(
        name="TableJoinSelectionAgent",
        model=llm,
        instruction=instruction,
        output_key="table_join_selection",
        generate_content_config=generate_content_config,
    )

from pathlib import Path


def create_editor(model_client, prompt_path: Path):
    from autogen_agentchat.agents import AssistantAgent
    return AssistantAgent(
        name="Editor",
        description="Reviews story drafts for requirements, coherence, age suitability, and safety.",
        model_client=model_client,
        system_message=prompt_path.read_text(encoding="utf-8"),
    )

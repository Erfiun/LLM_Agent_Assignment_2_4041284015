from pathlib import Path


def create_storyteller(model_client, prompt_path: Path):
    from autogen_agentchat.agents import AssistantAgent
    return AssistantAgent(
        name="Storyteller",
        description="Transforms an approved story into an engaging read-aloud narrative without changing its plot.",
        model_client=model_client,
        system_message=prompt_path.read_text(encoding="utf-8"),
    )

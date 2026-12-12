from pathlib import Path


def create_author(model_client, prompt_path: Path):
    from autogen_agentchat.agents import AssistantAgent
    return AssistantAgent(
        name="Author",
        description="Creates and revises personalized children's story drafts.",
        model_client=model_client,
        system_message=prompt_path.read_text(encoding="utf-8"),
    )

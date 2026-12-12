# Personalized Children's Story Generator

A multi-agent story generation project built with **Microsoft AutoGen AgentChat** and an OpenAI-compatible **AvalAI** endpoint. The workflow uses three independent agents: `Author`, `Editor`, and `Storyteller`.

## Workflow

1. `Author` creates a story draft from the input JSON.
2. `Editor` reviews the draft for requirement coverage, coherence, age suitability, and safety, then returns actionable feedback.
3. `Author` can revise the draft up to two times. The coordinator keeps the best available candidate.
4. `Storyteller` prepares the selected story for read-aloud delivery while preserving its plot, characters, moral, and ending.
5. `Editor` performs a final review of the storyteller's version.
6. The program writes the result using the required five-field JSON format.

## Requirements

- Python 3.10 or later
- An AvalAI API key and a model available to your account

## Installation

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configuration

Create a local `.env` file from the example. Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Set the following values in `.env`:

```env
AVALAI_API_KEY=your_api_key
AVALAI_BASE_URL=https://api.avalai.ir/v1
AVALAI_MODEL=gpt-4o-mini
```

Use a model identifier enabled for your AvalAI account. Keep `.env` private; do not commit API keys.

## Run

```bash
python main.py --input examples/input_01.json --output output.json
```

The output contains exactly these keys:

```json
{
  "story_id": "...",
  "title": "...",
  "story": "...",
  "moral": "...",
  "age_range": "..."
}
```

For a local template-based preview without API calls, add `--offline` to the command. This preview does not run the AutoGen agents.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Project Structure

```text
agents/       Agent definitions
prompts/      System instructions for each agent
examples/     Sample JSON inputs and outputs
logs/         Runtime logs
tests/        Automated tests
main.py       CLI entry point and workflow coordinator
report.md     Project report
```

Use fictional child profiles in test inputs. Do not include real identifying or sensitive information about children.

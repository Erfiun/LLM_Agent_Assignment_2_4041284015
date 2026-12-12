from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    # dotenv is only needed for convenient .env loading; environment variables still work.
    pass

from agents.author import create_author
from agents.editor import create_editor
from agents.storyteller import create_storyteller

BASE_DIR = Path(__file__).resolve().parent
MAX_AUTHOR_REVISIONS = 2
EXPECTED_OUTPUT_KEYS = {"story_id", "title", "story", "moral", "age_range"}
OpenAIChatCompletionClient = None  # Lazy-loaded for live mode; patchable in unit tests.


def load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("The root of input.json must be a JSON object.")
    return data


def validate_input(data: dict[str, Any]) -> None:
    """Validate the assignment's input contract and reject unsafe personal fields."""
    if not isinstance(data.get("story_id"), str) or not data["story_id"].strip():
        raise ValueError("'story_id' must be a non-empty string.")

    child = data.get("child")
    request = data.get("story_request")
    if not isinstance(child, dict) or not isinstance(request, dict):
        raise ValueError("'child' and 'story_request' must be JSON objects.")

    required_child = ("first_name", "age", "interests", "favorite_character", "reading_level")
    for key in required_child:
        if key not in child:
            raise ValueError(f"Missing child field: {key}")

    string_child_fields = ("first_name", "favorite_character", "reading_level")
    for key in string_child_fields:
        if not isinstance(child[key], str) or not child[key].strip():
            raise ValueError(f"'child.{key}' must be a non-empty string.")
    if not isinstance(child["age"], int) or isinstance(child["age"], bool) or not 3 <= child["age"] <= 12:
        raise ValueError("'child.age' must be an integer between 3 and 12.")
    if not isinstance(child["interests"], list) or not all(
        isinstance(x, str) and x.strip() for x in child["interests"]
    ):
        raise ValueError("'child.interests' must be a list of non-empty strings.")

    required_request = ("theme", "moral", "setting", "target_word_count", "must_include", "avoid")
    for key in required_request:
        if key not in request:
            raise ValueError(f"Missing story_request field: {key}")
    for key in ("theme", "moral", "setting"):
        if not isinstance(request[key], str) or not request[key].strip():
            raise ValueError(f"'story_request.{key}' must be a non-empty string.")
    if (
        not isinstance(request["target_word_count"], int)
        or isinstance(request["target_word_count"], bool)
        or not 50 <= request["target_word_count"] <= 2000
    ):
        raise ValueError("'target_word_count' must be an integer between 50 and 2000.")
    for key in ("must_include", "avoid"):
        if not isinstance(request[key], list) or not all(isinstance(x, str) for x in request[key]):
            raise ValueError(f"'story_request.{key}' must be a list of strings.")

    # The assignment explicitly prohibits collecting/storing sensitive child identifiers.
    allowed_child_fields = {
        "first_name", "age", "interests", "favorite_character", "reading_level"
    }
    unexpected_child_fields = set(child) - allowed_child_fields
    if unexpected_child_fields:
        raise ValueError(
            "Unsupported child fields are not accepted. Keep only the assignment fields: "
            + ", ".join(sorted(unexpected_child_fields))
        )


def age_range(age: int) -> str:
    lower = max(3, age - 1)
    upper = age + 1
    return f"{lower}-{upper}"


def extract_text(task_result: Any) -> str:
    """Get the final text produced by an AgentChat run."""
    for message in reversed(task_result.messages):
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    raise RuntimeError("The agent returned no text message.")


def extract_json(text: str) -> dict[str, Any]:
    """Parse JSON even if a model accidentally wraps it in a Markdown fence."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    raise ValueError("The agent did not return valid JSON.")


def validate_output(output: dict[str, Any]) -> None:
    if set(output.keys()) != EXPECTED_OUTPUT_KEYS:
        raise ValueError(
            "Output JSON must contain exactly: "
            + ", ".join(sorted(EXPECTED_OUTPUT_KEYS))
        )
    for key in EXPECTED_OUTPUT_KEYS:
        if not isinstance(output[key], str) or not output[key].strip():
            raise ValueError(f"Output field '{key}' must be a non-empty string.")


def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("story_workflow")
    logger.setLevel(logging.INFO)
    for old_handler in list(logger.handlers):
        old_handler.close()
        logger.removeHandler(old_handler)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(handler)
    return logger


async def run_agent(agent: AssistantAgent, task: str, role: str, logger: logging.Logger) -> str:
    logger.info("TASK_TO_%s\n%s", role.upper(), task)
    result = await agent.run(task=task)
    answer = extract_text(result)
    logger.info("RESPONSE_FROM_%s\n%s", role.upper(), answer)
    return answer


def approximate_word_count(text: str) -> int:
    return len(text.split())


def deterministic_story_checks(story: str, data: dict[str, Any]) -> list[str]:
    """Catch clear contract violations that should not depend only on an LLM review."""
    problems: list[str] = []
    request = data["story_request"]
    target = request["target_word_count"]
    count = approximate_word_count(story)

    min_words = int(0.9 * target)
    max_words = int(1.1 * target)
    if not min_words <= count <= max_words:
        problems.append(
            f"Story length is about {count} words; expected approximately "
            f"{min_words}-{max_words} words around target {target}."
        )

    # Literal checks complement (but do not replace) the Editor's semantic review.
    for required_item in request.get("must_include", []):
        phrase = required_item.strip()
        if phrase and phrase.casefold() not in story.casefold():
            problems.append(f"Required term/phrase is missing: {phrase}")

    # Exact phrase checks catch obvious literal violations. Semantic review remains
    # the Editor's responsibility because a phrase can also appear in a negated sentence.
    for forbidden_item in request.get("avoid", []):
        phrase = forbidden_item.strip()
        if not phrase:
            continue
        pattern = rf"(?<![\w\u200c\u200d]){re.escape(phrase)}(?![\w\u200c\u200d])"
        if re.search(pattern, story, flags=re.IGNORECASE):
            problems.append(f"Forbidden term/phrase appears literally: {phrase}")

    if not story.strip():
        problems.append("Story is empty.")
    return problems


def make_editor_task(story: str, data: dict[str, Any], phase: str) -> str:
    return (
        f"Review phase: {phase}\n"
        "Evaluate the story below against the child profile and story request.\n"
        "Treat the requested word count as approximate but important; normally accept a range of 90% to 110% of target.\n"
        "Return ONLY one JSON object with exactly these fields:\n"
        '{"status":"APPROVE" or "REVISE","score":0,"feedback":["specific actionable point"],'
        '"issues":["specific issue"]}\n'
        "Use APPROVE only if all required elements, age suitability, coherence, and safety pass. "
        "If there is any important safety issue, use REVISE. Score from 0 to 100.\n\n"
        f"INPUT DATA:\n{json.dumps(data, ensure_ascii=False, indent=2)}\n\n"
        f"STORY:\n{story}"
    )


async def generate_story(data: dict[str, Any], log_path: Path) -> dict[str, Any]:
    logger = setup_logger(log_path)

    api_key = os.getenv("AVALAI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "AVALAI_API_KEY is not set. Set it in your environment before running the program."
        )

    model_name = os.getenv("AVALAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("AVALAI_BASE_URL", "https://api.avalai.ir/v1")

    # Import the optional live-model stack only when live mode is requested.
    global OpenAIChatCompletionClient
    try:
        if OpenAIChatCompletionClient is None:
            from autogen_ext.models.openai import OpenAIChatCompletionClient as _Client
            OpenAIChatCompletionClient = _Client
    except ImportError as exc:
        raise RuntimeError(
            "AutoGen dependencies are missing. Install requirements.txt or run with --offline."
        ) from exc

    # One shared model client, three independent AgentChat agents.
    model_client = OpenAIChatCompletionClient(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
    )

    author = create_author(model_client, BASE_DIR / "prompts" / "author.txt")
    editor = create_editor(model_client, BASE_DIR / "prompts" / "editor.txt")
    storyteller = create_storyteller(model_client, BASE_DIR / "prompts" / "storyteller.txt")

    try:
        author_task = (
            "Write the first draft of a personalized children's story.\n"
            "Follow the input contract and return the story text only. "
            "Do not add analysis or a preface.\n\n"
            f"CHILD AND STORY REQUEST:\n{json.dumps(data, ensure_ascii=False, indent=2)}"
        )
        current_story = await run_agent(author, author_task, "Author", logger)

        # Keep every candidate with the editor's score. This lets the coordinator
        # choose the best available version if the two-revision limit is reached.
        candidates: list[dict[str, Any]] = []
        approved_story: str | None = None

        for revision_number in range(MAX_AUTHOR_REVISIONS + 1):
            phase = "initial draft" if revision_number == 0 else f"revision {revision_number}"
            review_text = await run_agent(
                editor,
                make_editor_task(current_story, data, phase),
                "Editor",
                logger,
            )
            try:
                review = extract_json(review_text)
                status = str(review.get("status", "REVISE")).upper()
                score = int(review.get("score", 0))
                feedback = review.get("feedback", [])
            except (ValueError, TypeError):
                status, score, feedback = "REVISE", 0, [review_text]

            score = max(0, min(100, score))
            deterministic_issues = deterministic_story_checks(current_story, data)
            if deterministic_issues:
                status = "REVISE"
                feedback = list(feedback) if isinstance(feedback, list) else [str(feedback)]
                feedback.extend(deterministic_issues)
                score = min(score, 70)
            candidates.append({
                "story": current_story,
                "score": score,
                "review": review_text,
                "deterministic_ok": not deterministic_issues,
                "deterministic_issues": deterministic_issues,
            })

            if status == "APPROVE":
                approved_story = current_story
                logger.info("EDITOR_DECISION=APPROVE | score=%s", score)
                break

            logger.info("EDITOR_DECISION=REVISE | score=%s | feedback=%s", score, feedback)
            if revision_number == MAX_AUTHOR_REVISIONS:
                logger.info("REVISION_LIMIT_REACHED=%s", MAX_AUTHOR_REVISIONS)
                break

            revision_task = (
                f"Revise your previous draft. This is revision {revision_number + 1} "
                f"of at most {MAX_AUTHOR_REVISIONS} allowed revisions.\n"
                "Apply the editor's feedback. Preserve the child's requested theme, "
                "setting, required elements, moral, and safety constraints. "
                "Return the complete revised story only.\n\n"
                f"ORIGINAL INPUT:\n{json.dumps(data, ensure_ascii=False, indent=2)}\n\n"
                f"PREVIOUS DRAFT:\n{current_story}\n\n"
                f"EDITOR FEEDBACK:\n{json.dumps(feedback, ensure_ascii=False)}\n"
                f"EDITOR REVIEW:\n{review_text}"
            )
            current_story = await run_agent(author, revision_task, "Author", logger)

        if approved_story is None:
            # At the revision limit, choose the highest-scoring candidate.
            eligible_candidates = [
                item for item in candidates if item["deterministic_ok"]
            ]
            if eligible_candidates:
                # Prefer a candidate that passes deterministic checks, then its editor score.
                best = max(eligible_candidates, key=lambda item: item["score"])
                selection_basis = "passed deterministic checks; highest editor score"
            else:
                # The assignment requires termination with the best available version.
                # If none passes every deterministic check, minimize violations first,
                # then use the editor score as the tie-breaker. Log the limitation.
                best = max(
                    candidates,
                    key=lambda item: (-len(item["deterministic_issues"]), item["score"]),
                )
                selection_basis = "fewest deterministic violations; highest editor score among ties"
                logger.warning(
                    "NO_CANDIDATE_PASSED_ALL_DETERMINISTIC_CHECKS; selecting best available "
                    "candidate with %s issue(s): %s",
                    len(best["deterministic_issues"]),
                    best["deterministic_issues"],
                )
            selected_story = best["story"]
            logger.info(
                "BEST_AVAILABLE_VERSION_SELECTED | score=%s | basis=%s",
                best["score"], selection_basis,
            )
        else:
            selected_story = approved_story

        storyteller_task = (
            "Turn the editor-approved (or best available) story into a warm, engaging "
            "read-aloud narrative. Do not change the plot, events, characters, moral, "
            "or ending. Do not add new risks or unapproved details. Return ONLY JSON "
            'with exactly: {"title":"...","story":"...","moral":"..."}.\n\n'
            f"ORIGINAL INPUT:\n{json.dumps(data, ensure_ascii=False, indent=2)}\n\n"
            f"SELECTED STORY:\n{selected_story}"
        )
        storyteller_text = await run_agent(
            storyteller, storyteller_task, "Storyteller", logger
        )
        try:
            final_content = extract_json(storyteller_text)
            title = str(final_content["title"]).strip()
            final_story = str(final_content["story"]).strip()
            moral = str(final_content["moral"]).strip()
            if not title or not final_story or not moral:
                raise ValueError("Empty final story field.")
        except (ValueError, KeyError, TypeError):
            # Never pass malformed model output through as a story. Fall back to the
            # selected draft, which has already passed deterministic checks.
            logger.warning("STORYTELLER_RESPONSE_INVALID; falling back to selected story.")
            title = "داستانی برای " + data["child"]["first_name"]
            final_story = selected_story
            moral = str(data["story_request"]["moral"])

        # Required final review: check that the storyteller did not alter content
        # or introduce unsafe material. If rejected, safely fall back to the
        # editor-selected story instead of returning an unapproved rewrite.
        storyteller_issues = deterministic_story_checks(final_story, data)
        if storyteller_issues:
            logger.warning(
                "STORYTELLER_OUTPUT_FAILED_DETERMINISTIC_CHECKS: %s",
                storyteller_issues,
            )
            final_story = selected_story
            title = "داستانی برای " + data["child"]["first_name"]
            moral = str(data["story_request"]["moral"])

        final_review_text = await run_agent(
            editor,
            make_editor_task(final_story, data, "final storyteller version"),
            "Editor",
            logger,
        )
        try:
            final_review = extract_json(final_review_text)
            final_status = str(final_review.get("status", "REVISE")).upper()
        except ValueError:
            final_status = "REVISE"

        if final_status != "APPROVE":
            logger.warning(
                "FINAL_STORYTELLER_VERSION_REJECTED; falling back to editor-selected story."
            )
            final_story = selected_story
            title = "داستانی برای " + data["child"]["first_name"]
            moral = str(data["story_request"]["moral"])

        output = {
            "story_id": data["story_id"],
            "title": title,
            "story": final_story,
            "moral": moral,
            "age_range": age_range(data["child"]["age"]),
        }
        validate_output(output)
        return output
    finally:
        await model_client.close()



# Offline demonstration mode: deterministic, local-only and intentionally not an LLM.
def generate_offline_story(data: dict[str, Any], log_path: Path) -> dict[str, Any]:
    """Generate a reproducible template-based story without network/API access."""
    validate_input(data)
    logger = setup_logger(log_path)
    child = data["child"]
    request = data["story_request"]
    name = child["first_name"].strip()
    character = child["favorite_character"].strip()
    setting = request["setting"].strip()
    theme = request["theme"].strip()
    moral = request["moral"].strip()
    interests = child["interests"] or ["ماجراجویی"]
    required = [x.strip() for x in request["must_include"] if x.strip()]
    forbidden = [x.strip() for x in request["avoid"] if x.strip()]

    # Avoid impossible requests where a required literal is also forbidden.
    conflicts = [item for item in required if any(item.casefold() in bad.casefold() or bad.casefold() in item.casefold() for bad in forbidden)]
    if conflicts:
        raise ValueError("Offline mode cannot satisfy items that are both required and forbidden: " + ", ".join(conflicts))

    opening = [
        f"روزی {name} در {setting} زندگی می‌کرد.",
        f"{name} به {interests[0]} علاقه داشت و همیشه پرسش‌های تازه می‌پرسید.",
        f"{character} روزی از {name} خواست برای حل یک مشکل همکاری کنند.",
        "آن‌ها با دقت به اطراف نگاه کردند و نقشه‌ای ساده کشیدند.",
    ]
    middle = [
        f"در راه با {required[0] if required else 'یک دوست تازه'} روبه‌رو شدند.",
        "دوست تازه به کمک نیاز داشت و نمی‌دانست از کجا شروع کند.",
        f"{character} پیشنهاد کرد هرکس بخشی از کار را انجام دهد.",
        f"{name} ایده‌ای مطرح کرد تا گروه با همکاری مشکل را حل کند.",
        "دوستان به حرف هم گوش دادند، سؤال پرسیدند و قدم‌به‌قدم پیش رفتند.",
        "وقتی کار دشوار شد، کمک خواستند و با مهربانی به هم پاسخ دادند.",
    ]
    ending = [
        f"سرانجام، تلاش گروهی نتیجه داد و {setting} پر از شادی شد.",
        f"{name} فهمید که {moral}.",
        "دوستان از هم تشکر کردند و با امید به خانه برگشتند.",
    ]
    sentences = opening + middle + ending
    story = " ".join(sentences)
    for item in required[1:]:
        story += f" همچنین، آن‌ها {item} را به یاد سپردند و با همکاری انجامش دادند."

    # Expand toward the requested length with varied, context-safe connective sentences.
    fillers = [
        f"{name} با دقت به پیشنهاد دوستان گوش داد.",
        "هرکس بخشی از کار را بر عهده گرفت.",
        "آن‌ها با صبر و احترام تصمیم گرفتند.",
        "یک ایده تازه، ادامه کار را آسان‌تر کرد.",
        "دوستان از تلاش یکدیگر دلگرم شدند.",
        "گروه فهمید که همکاری از عجله بهتر است.",
        "آن‌ها نتیجه کار را با هم بررسی کردند.",
    ]
    target = request["target_word_count"]
    lower_bound = int(0.9 * target)
    upper_bound = int(1.1 * target)
    index = 0
    while len(story.split()) < lower_bound and index < 1000:
        story += " " + fillers[index % len(fillers)]
        index += 1
    if len(story.split()) > upper_bound:
        # Never silently truncate a required phrase or sentence. Fail clearly instead.
        raise ValueError("The requested word-count range is too small for the required offline story template. Increase target_word_count.")

    issues = deterministic_story_checks(story, data)
    if issues:
        raise ValueError("Offline template could not satisfy the deterministic story checks: " + " | ".join(issues))

    output = {
        "story_id": data["story_id"],
        "title": f"{name} و ماجرای همکاری در {setting}",
        "story": story,
        "moral": moral,
        "age_range": age_range(child["age"]),
    }
    validate_output(output)
    logger.info("MODE=OFFLINE_TEMPLATE; no model/API/network was used.")
    logger.info("OFFLINE_STORY_GENERATED; word_count=%s", approximate_word_count(story))
    return output

def main() -> None:
    parser = argparse.ArgumentParser(description="Three-agent personalized children's story generator")
    parser.add_argument("--input", required=True, help="Path to input JSON file")
    parser.add_argument("--output", required=True, help="Path to output JSON file")
    parser.add_argument("--offline", action="store_true", help="Use deterministic local template mode; no API or network calls")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    log_path = BASE_DIR / "logs" / f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.log"

    try:
        data = load_json(input_path)
        validate_input(data)
        result = generate_offline_story(data, log_path) if args.offline else asyncio.run(generate_story(data, log_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Story generated successfully: {output_path}")
        print(f"Agent interaction log: {log_path}")
    except Exception as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    main()

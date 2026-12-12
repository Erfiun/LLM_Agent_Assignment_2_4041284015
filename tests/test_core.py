import importlib
import json
import sys
import types
import unittest


def install_autogen_import_stubs():
    agentchat = types.ModuleType("autogen_agentchat")
    agents_module = types.ModuleType("autogen_agentchat.agents")

    class AssistantAgent:
        def __init__(self, *args, **kwargs):
            pass

    agents_module.AssistantAgent = AssistantAgent
    agentchat.agents = agents_module

    ext = types.ModuleType("autogen_ext")
    models = types.ModuleType("autogen_ext.models")
    openai_module = types.ModuleType("autogen_ext.models.openai")

    class OpenAIChatCompletionClient:
        def __init__(self, *args, **kwargs):
            pass

    openai_module.OpenAIChatCompletionClient = OpenAIChatCompletionClient
    sys.modules.setdefault("autogen_agentchat", agentchat)
    sys.modules.setdefault("autogen_agentchat.agents", agents_module)
    sys.modules.setdefault("autogen_ext", ext)
    sys.modules.setdefault("autogen_ext.models", models)
    sys.modules.setdefault("autogen_ext.models.openai", openai_module)


install_autogen_import_stubs()
main = importlib.import_module("main")


class CoreValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "story_id": "test_01",
            "child": {
                "first_name": "آراد",
                "age": 7,
                "interests": ["فضا", "دایناسورها"],
                "favorite_character": "ربات مهربان",
                "reading_level": "ابتدایی",
            },
            "story_request": {
                "theme": "دوستی و همکاری",
                "moral": "کمک خواستن نشانه ضعف نیست",
                "setting": "ایستگاه فضایی",
                "target_word_count": 100,
                "must_include": ["دایناسور کوچک"],
                "avoid": ["خشونت", "ترس شدید"],
            },
        }

    def test_valid_input(self):
        main.validate_input(self.data)

    def test_rejects_missing_story_request_field(self):
        invalid = json.loads(json.dumps(self.data, ensure_ascii=False))
        del invalid["story_request"]["theme"]
        with self.assertRaises(ValueError):
            main.validate_input(invalid)

    def test_rejects_sensitive_child_field(self):
        invalid = json.loads(json.dumps(self.data, ensure_ascii=False))
        invalid["child"]["phone_number"] = "000"
        with self.assertRaises(ValueError):
            main.validate_input(invalid)

    def test_rejects_unrecognized_child_fields(self):
        invalid = json.loads(json.dumps(self.data, ensure_ascii=False))
        invalid["child"]["birth_date"] = "2018-01-01"
        with self.assertRaises(ValueError):
            main.validate_input(invalid)

    def test_age_range(self):
        self.assertEqual(main.age_range(7), "6-8")
        self.assertEqual(main.age_range(5), "4-6")

    def test_extract_json_with_markdown_fence(self):
        parsed = main.extract_json('```json\n{"status":"APPROVE"}\n```')
        self.assertEqual(parsed["status"], "APPROVE")

    def test_output_contract(self):
        output = {
            "story_id": "test_01",
            "title": "عنوان",
            "story": "متن داستان",
            "moral": "پیام",
            "age_range": "6-8",
        }
        main.validate_output(output)
        invalid = dict(output)
        invalid["extra"] = "not allowed"
        with self.assertRaises(ValueError):
            main.validate_output(invalid)

    def test_forbidden_phrase_is_caught(self):
        story = "در پایان، شخصیت اصلی از خشونت برای حل مشکل استفاده کرد."
        issues = main.deterministic_story_checks(story, self.data)
        self.assertTrue(any("خشونت" in issue for issue in issues))

    def test_forbidden_phrase_uses_word_boundaries(self):
        # A forbidden word must not be reported when it is only a substring
        # of a longer word. Punctuation around the complete word still counts.
        story = ("خشونت‌آمیز نیست؛ شخصیت از خشونت‌پرهیز بودن خود گفت. " * 30)
        issues = main.deterministic_story_checks(story, self.data)
        self.assertFalse(any("خشونت" in issue for issue in issues))

        story_with_phrase = ("او از خشونت، برای حل مشکل استفاده نکرد. " * 30)
        issues = main.deterministic_story_checks(story_with_phrase, self.data)
        self.assertTrue(any("خشونت" in issue for issue in issues))

    def test_word_count_is_checked(self):
        story = "یک دو سه"
        issues = main.deterministic_story_checks(story, self.data)
        self.assertTrue(any("Story length" in issue for issue in issues))

    def test_required_elements_are_checked(self):
        story = "این داستان فقط درباره یک ربات است. " * 30
        issues = main.deterministic_story_checks(story, self.data)
        self.assertTrue(any("Required term/phrase is missing" in issue for issue in issues))

    def test_offline_mode_generates_valid_contract_without_api_key(self):
        import tempfile
        from pathlib import Path

        data = {
            "story_id": "offline_01",
            "child": {"first_name": "آراد", "age": 7, "interests": ["فضا"], "favorite_character": "ربات مهربان", "reading_level": "ابتدایی"},
            "story_request": {"theme": "دوستی و همکاری", "moral": "کمک خواستن نشانه ضعف نیست", "setting": "ایستگاه فضایی", "target_word_count": 300, "must_include": ["دایناسور کوچک"], "avoid": ["خشونت"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = main.generate_offline_story(data, Path(tmp) / "offline.log")
        main.validate_output(output)
        self.assertIn("دایناسور کوچک", output["story"])
        self.assertFalse(main.deterministic_story_checks(output["story"], data))

    def test_offline_mode_rejects_required_forbidden_conflict(self):
        import tempfile
        from pathlib import Path
        data = {
            "story_id": "offline_conflict",
            "child": {"first_name": "آراد", "age": 7, "interests": [], "favorite_character": "ربات", "reading_level": "ابتدایی"},
            "story_request": {"theme": "همکاری", "moral": "مهربانی", "setting": "پارک", "target_word_count": 100, "must_include": ["خشونت"], "avoid": ["خشونت"]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                main.generate_offline_story(data, Path(tmp) / "offline.log")


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeTaskResult:
    def __init__(self, content):
        self.messages = [FakeMessage(content)]


class FakeAgent:
    def __init__(self, responses):
        self.responses = list(responses)
        self.tasks = []

    async def run(self, task):
        self.tasks.append(task)
        if not self.responses:
            raise AssertionError("FakeAgent ran out of scripted responses.")
        return FakeTaskResult(self.responses.pop(0))


class FakeModelClient:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.closed = False

    async def close(self):
        self.closed = True


class WorkflowIntegrationTests(unittest.TestCase):
    def test_complete_three_agent_workflow_with_two_revisions(self):
        import asyncio
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        data = {
            "story_id": "integration_01",
            "child": {
                "first_name": "آراد",
                "age": 7,
                "interests": ["فضا"],
                "favorite_character": "ربات",
                "reading_level": "ابتدایی",
            },
            "story_request": {
                "theme": "همکاری",
                "moral": "با همکاری مشکل حل می‌شود",
                "setting": "ایستگاه",
                "target_word_count": 15,
                "must_include": ["ربات"],
                "avoid": ["خشونت"],
            },
        }
        first_draft = "آراد و ربات در ایستگاه فضایی با همکاری مشکل را به خوبی حل کردند."
        revised_draft = "آراد و ربات مهربان در ایستگاه فضایی با همکاری مشکل تازه را به خوبی حل کردند."
        final_draft = "آراد و ربات مهربان در ایستگاه فضایی با همکاری، راه‌حل تازه‌ای برای مشکل پیدا کردند."
        storyteller_json = json.dumps({
            "title": "آراد و ربات مهربان",
            "story": final_draft,
            "moral": "با همکاری مشکل حل می‌شود",
        }, ensure_ascii=False)

        author_agent = FakeAgent([first_draft, revised_draft, final_draft])
        editor_agent = FakeAgent([
            json.dumps({
                "status": "REVISE", "score": 65,
                "feedback": ["یک گفت‌وگوی کوتاه برای روشن شدن همکاری اضافه کن."],
                "issues": ["همکاری در نسخه اول به اندازه کافی نشان داده نشده."]
            }, ensure_ascii=False),
            json.dumps({
                "status": "REVISE", "score": 78,
                "feedback": ["راه‌حل گروهی را روشن‌تر و نتیجه آن را مشخص‌تر کن."],
                "issues": ["نتیجه همکاری هنوز دقیق نیست."]
            }, ensure_ascii=False),
            json.dumps({
                "status": "APPROVE", "score": 92,
                "feedback": [], "issues": []
            }),
            json.dumps({
                "status": "APPROVE", "score": 94,
                "feedback": [], "issues": []
            }),
        ])
        storyteller_agent = FakeAgent([storyteller_json])

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "workflow.log"
            patches = [
                patch.object(main, "OpenAIChatCompletionClient", FakeModelClient),
                patch.object(main, "create_author", return_value=author_agent),
                patch.object(main, "create_editor", return_value=editor_agent),
                patch.object(main, "create_storyteller", return_value=storyteller_agent),
                patch.dict(os.environ, {"AVALAI_API_KEY": "test-key"}),
            ]
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                output = asyncio.run(main.generate_story(data, log_path))

        self.assertEqual(set(output), main.EXPECTED_OUTPUT_KEYS)
        self.assertEqual(output["story"], final_draft)
        self.assertEqual(len(author_agent.tasks), 3)
        self.assertIn("revision 1", author_agent.tasks[1])
        self.assertIn("revision 2", author_agent.tasks[2])
        self.assertEqual(len(editor_agent.tasks), 4)
        self.assertEqual(len(storyteller_agent.tasks), 1)

    def test_selects_best_available_candidate_when_none_passes_deterministic_checks(self):
        import asyncio
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        data = {
            "story_id": "fallback_01",
            "child": {
                "first_name": "آراد", "age": 7, "interests": ["فضا"],
                "favorite_character": "ربات", "reading_level": "ابتدایی",
            },
            "story_request": {
                "theme": "همکاری", "moral": "همکاری مهم است", "setting": "ایستگاه",
                "target_word_count": 100, "must_include": ["دایناسور کوچک"],
                "avoid": ["خشونت"],
            },
        }
        # Neither draft includes the required phrase or reaches the requested length.
        draft_low = "آراد و ربات در ایستگاه فضایی همکاری کردند."
        draft_high = "آراد و ربات مهربان در ایستگاه فضایی با همکاری مشکل را حل کردند."
        storyteller_json = json.dumps({
            "title": "آراد و ربات", "story": draft_high,
            "moral": "همکاری مهم است",
        }, ensure_ascii=False)
        author_agent = FakeAgent([draft_low, draft_high, draft_high])
        editor_agent = FakeAgent([
            json.dumps({"status":"REVISE","score":30,"feedback":["اصلاح کن"]}),
            json.dumps({"status":"REVISE","score":80,"feedback":["اصلاح کن"]}),
            json.dumps({"status":"REVISE","score":85,"feedback":["اصلاح کن"]}),
            json.dumps({"status":"APPROVE","score":90,"feedback":[]}),
        ])
        storyteller_agent = FakeAgent([storyteller_json])

        with tempfile.TemporaryDirectory() as temp_dir:
            log_path = Path(temp_dir) / "workflow.log"
            with patch.object(main, "OpenAIChatCompletionClient", FakeModelClient), \
                 patch.object(main, "create_author", return_value=author_agent), \
                 patch.object(main, "create_editor", return_value=editor_agent), \
                 patch.object(main, "create_storyteller", return_value=storyteller_agent), \
                 patch.dict(os.environ, {"AVALAI_API_KEY": "test-key"}):
                output = asyncio.run(main.generate_story(data, log_path))
                log_text = log_path.read_text(encoding="utf-8")

        self.assertEqual(output["story"], draft_high)
        self.assertEqual(len(author_agent.tasks), 3)
        self.assertIn("NO_CANDIDATE_PASSED_ALL_DETERMINISTIC_CHECKS", log_text)
        self.assertIn("BEST_AVAILABLE_VERSION_SELECTED", log_text)



if __name__ == "__main__":
    unittest.main()

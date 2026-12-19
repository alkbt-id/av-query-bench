"""Offline regression checks for the inventory example in model requests."""

import unittest

from providers import CLOUD, json_request, payload


SOFTWARE_EXAMPLE = ["Mozilla Firefox", "Mozilla Thunderbird", "7-Zip"]
EXPECTED_QUESTIONS = {
    False: "Найди все рабочие станции без антивируса.",
    True: "Найди все рабочие станции с антивирусом.",
}


class PromptTest(unittest.TestCase):
    def assert_software_example(self, system_prompt):
        """Check the system prompt string for three exact consecutive lines."""
        self.assertIn(
            "\n" + "\n".join(SOFTWARE_EXAMPLE) + "\n",
            "\n" + system_prompt + "\n",
        )

    def test_all_model_payloads_preserve_example_and_question(self):
        for provider, models in {**CLOUD, "ollama": ["model:latest"]}.items():
            for model in models:
                for target, question in EXPECTED_QUESTIONS.items():
                    with self.subTest(provider=provider, model=model, target=target):
                        body = payload(provider, model, target)
                        if provider == "openai":
                            prompt = body["instructions"]
                            user_message = body["input"][-1]
                        else:
                            messages = body["messages"]
                            prompt = body["system"] if provider == "anthropic" else messages[0]["content"]
                            user_message = messages[-1]

                        self.assert_software_example(prompt)
                        self.assertEqual(user_message, {"role": "user", "content": question})

    def test_ollama_json_fallback_preserves_example_and_question(self):
        for target, question in EXPECTED_QUESTIONS.items():
            with self.subTest(target=target):
                messages = json_request(payload("ollama", "model:latest", target))["messages"]
                self.assert_software_example(messages[0]["content"])
                self.assertEqual(messages[-1], {"role": "user", "content": question})


if __name__ == "__main__":
    unittest.main()

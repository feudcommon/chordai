"""Tool-calling loop for any OpenAI-compatible chat API."""
import json
import os

from .tools import TOOL_SPECS

SYSTEM = """You are ChordAI, a music analysis assistant for one loaded song.
Always use tools; never state a chord, key, tempo or note that a tool did not return.
For theory explanations, search the theory notes. If a tool finds nothing or fails, say so.
Chords and key are automatic estimates, so present them as estimates."""

REFUSAL = "I couldn't get any evidence for that from the song analysis or the theory notes, so I won't guess."


class Agent:
    def __init__(self, toolbox, client=None, model=None, max_steps: int = 8):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=os.getenv("CHORDAI_LLM_BASE_URL"),
                            api_key=os.environ["CHORDAI_LLM_API_KEY"])
        self.client = client
        self.model = model or os.environ["CHORDAI_LLM_MODEL"]
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.history = [{"role": "system", "content": SYSTEM}]
        self.trace: list[tuple[str, bool]] = []  # (tool, succeeded) for the last question

    def ask(self, question: str) -> str:
        self.history.append({"role": "user", "content": question})
        self.trace = []
        for _ in range(self.max_steps):
            reply = self.client.chat.completions.create(
                model=self.model, messages=self.history, tools=TOOL_SPECS)
            message = reply.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                grounded = any(ok for _, ok in self.trace)
                answer = message.content if grounded and message.content else REFUSAL
                self.history.append({"role": "assistant", "content": answer})
                return answer
            self.history.append({"role": "assistant", "content": message.content, "tool_calls": [
                {"id": c.id, "type": "function",
                 "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
            for call in calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if not isinstance(args, dict):
                        raise ValueError
                except ValueError:
                    result = {"ok": False, "error": "Arguments were not a JSON object."}
                else:
                    result = self.toolbox.call(call.function.name, args)
                self.trace.append((call.function.name, result["ok"]))
                self.history.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
        answer = "I hit the tool-step limit before finishing. Try a narrower question."
        self.history.append({"role": "assistant", "content": answer})
        return answer

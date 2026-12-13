"""Gemini if you have a key, a scripted stand-in if you do not.

You do not need to edit this file.
The stand-in matches keywords. It is not intelligent, it only lets the code run.
"""
import os

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class OfflineModel(BaseChatModel):
    tool_names: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "offline-stand-in"

    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or getattr(t, "__name__", None) for t in tools]
        return OfflineModel(tool_names=names)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = next(str(m.content) for m in reversed(messages) if isinstance(m, HumanMessage)).lower()
        last = messages[-1]
        if "Triage" in self.tool_names:
            msg = self._call("Triage", self._triage(text))
        elif isinstance(last, ToolMessage):
            msg = AIMessage(content=f"Thanks for your message. Our policy says: {last.content}")
        elif "search_policy" in self.tool_names:
            msg = self._call("search_policy", {"topic": "warranty"})
        else:
            msg = AIMessage(content="I cannot look that up. A colleague will reply.")
        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _call(name, args):
        return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": "offline-1"}])

    @staticmethod
    def _triage(text):
        if "warranty" in text or "garantie" in text:
            intent = "warranty"
        elif "refund" in text or "cracked" in text:
            intent = "refund"
        elif "where is" in text or "waar is" in text:
            intent = "order_status"
        else:
            intent = "other"
        return {
            "intent": intent,
            "language": "nl" if ("waar is" in text or "garantie" in text) else "en",
            "pressure": "review" in text,
            "legal": "lawyer" in text,
        }


def get_model() -> BaseChatModel:
    if os.getenv("GOOGLE_API_KEY") and not os.getenv("OFFLINE"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", DEFAULT_MODEL))
    return OfflineModel()

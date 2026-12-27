"""Step 1: the very basics.

A prompt template fills in a variable, the model answers, and a parser turns
the model's message into a plain string. The three pieces are joined with
``|`` into one runnable "chain".
"""

from __future__ import annotations

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a patient teacher. Keep answers to one short paragraph."),
        ("human", "Explain {topic} in simple words."),
    ]
)


def build_chain(model: BaseChatModel):
    """prompt -> model -> plain text."""
    return PROMPT | model | StrOutputParser()


def explain(model: BaseChatModel, topic: str) -> str:
    return build_chain(model).invoke({"topic": topic})

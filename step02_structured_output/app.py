"""Step 2: structured output with Pydantic.

Free text is hard for code to use. Here the model reads a sentence and
returns JSON that matches a Pydantic model, so the rest of the program gets a
typed object (or a clear validation error) instead of a string.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field


class TodoItem(BaseModel):
    """One thing to do, pulled out of a sentence."""

    title: str = Field(min_length=1, description="Short title of the task")
    due: str | None = Field(default=None, description="Day it is due, e.g. 'friday', or null")
    priority: Literal["low", "medium", "high"] = Field(default="medium")


parser = PydanticOutputParser(pydantic_object=TodoItem)

PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", "Extract a to-do item from the user's sentence.\n{format_instructions}"),
        ("human", "Sentence: {sentence}"),
    ]
).partial(format_instructions=parser.get_format_instructions())


def build_chain(model: BaseChatModel):
    """prompt -> model -> TodoItem."""
    return PROMPT | model | parser


def extract_todo(model: BaseChatModel, sentence: str) -> TodoItem:
    return build_chain(model).invoke({"sentence": sentence})

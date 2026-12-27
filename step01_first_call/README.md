# Step 1: First model call

**You learn:** prompt templates, chat models, output parsers, and joining them with `|`.

```python
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a patient teacher. Keep answers to one short paragraph."),
    ("human", "Explain {topic} in simple words."),
])
chain = PROMPT | model | StrOutputParser()
chain.invoke({"topic": "recursion"})  # -> a plain string
```

- `ChatPromptTemplate` turns `{"topic": ...}` into a list of messages.
- The model takes messages and returns an `AIMessage`.
- `StrOutputParser` takes the message and returns its text.

```bash
python -m step01_first_call closures
pytest step01_first_call
```

Next: [step 2](../step02_structured_output) gets typed data back instead of text.

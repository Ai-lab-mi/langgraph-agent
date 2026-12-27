# Step 2: Structured output with Pydantic

**You learn:** asking the model for JSON that matches a schema, and getting a validated Python object back.

```python
class TodoItem(BaseModel):
    title: str
    due: str | None = None
    priority: Literal["low", "medium", "high"] = "medium"

parser = PydanticOutputParser(pydantic_object=TodoItem)
chain = PROMPT.partial(format_instructions=parser.get_format_instructions()) | model | parser
chain.invoke({"sentence": "Remind me to send the report by friday, it's urgent"})
# TodoItem(title='Send the report', due='friday', priority='high')
```

- `get_format_instructions()` puts the JSON schema into the prompt.
- The parser also accepts JSON wrapped in a ```json code fence.
- Wrong values (for example `"priority": "extreme"`) raise `OutputParserException`, so bad output never reaches your code silently.

```bash
python -m step02_structured_output "water the plants tomorrow"
pytest step02_structured_output
```

Next: [step 3](../step03_tools) lets the model ask for functions to be run.

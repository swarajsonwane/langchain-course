# ReAct Agent (Prompt-Based, From Scratch)

Notes for [ReAct.py](../ReAct.py) on the `project/ReAct` branch.

## What This Code Does

This implements the **ReAct** (**Re**ason + **Act**) agent pattern **from scratch** using plain text prompts and regex parsing—no LangChain agent wrapper and no native `tools=` JSON schema passed to Ollama.

The LLM (`qwen3:1.7b` via `ollama.chat`) has no idea it is calling tools via an API. All "agency" comes from:
1. A structured prompt teaching the `Thought → Action → Action Input → Observation → Final Answer` loop.
2. A stop token (`\nObservation`) that pauses generation right before the model could hallucinate a tool result.
3. Python regexes that parse the model's text, execute the matching function, and feed the real result back into the prompt.

---

## Step-by-Step Breakdown

### 1. Tools & Dynamic Descriptions (`inspect`)
- Defines two Python functions decorated with `@traceable(run_type="tool")` for LangSmith tracing:
  - `get_product_price(product: str) -> float`
  - `apply_discount(price: float, discount_tier: str) -> float` (casts `price = float(price)` because regex-parsed args arrive as **strings**, not numbers!)
- Replaces the manual JSON schemas from `project/AgentRaw` with `get_tool_descriptions(tools_dict)`:
  ```python
  original_function = getattr(tool_function, "__wrapped__", tool_function)
  signature = inspect.signature(original_function)
  docstring = inspect.getdoc(tool_function) or ""
  ```
- **Why `__wrapped__`?** `@traceable` wraps the function and alters its signature (e.g., adding `*, config=None`). Reading `__wrapped__` recovers the original function signature for the prompt.

### 2. The ReAct Prompt (`react_prompt`)
Embeds:
- **Strict rules** (never guess prices, pass exact price to `apply_discount`, never do discount math manually, ask if tier is missing).
- **Tool descriptions & names** injected directly as plain text.
- **Required format**:
  ```text
  Question: ...
  Thought: ...
  Action: ...
  Action Input: ... (comma-separated values)
  Observation: ...
  ... (repeats as needed)
  Thought: I now know the final answer
  Final Answer: ...
  ```
- Ends with `Question: {{question}}\nThought:` (double braces escape `{question}` inside the outer f-string so `.format(question=question)` fills it in later).

### 3. Calling the LLM Without `tools=`
```python
response = ollama_chat_traced(
    model=MODEL,
    messages=[{"role": "user", "content": full_prompt}],
    options={"stop": ["\nObservation"], "temperature": 0},
)
```
- **No `tools=` argument** — Ollama treats this as a plain text completion.
- **`stop: ["\nObservation"]`** — stops the model immediately after it outputs `Action Input: ...` so Python can run the real tool instead of letting the model invent an `Observation`.
- **`temperature: 0`** — keeps formatting deterministic so regex parsing is more reliable.
- **Single `user` message** — replaces the `system` + `user` message list from `AgentRaw`.

### 4. Parsing the Output (`re`)
Each iteration (up to `MAX_ITERATIONS = 10`):
1. **Check for final answer first:**
   ```python
   re.search(r"Final Answer:\s*(.+)", output)
   ```
   If found, prints and returns it.
2. **Otherwise parse the tool call:**
   ```python
   action_match = re.search(r"Action:\s*(.+)", output)
   action_input_match = re.search(r"Action Input:\s*(.+)", output)
   ```
   If either is missing, prints an error and breaks out of the loop.
3. **Parse arguments from text:**
   ```python
   raw_args = [x.strip() for x in tool_input_raw.split(",")]
   args = [x.split("=", 1)[-1].strip().strip("'\"") for x in raw_args]
   ```
   Splits on commas and strips optional `key=` prefixes and quotes (so both `1299.99, gold` and `price=1299.99, discount_tier='gold'` work).
4. **Execute tool** with `tools[tool_name](*args)` (or record an error string if the tool name isn't in `tools`).

### 5. Growing `scratchpad` History
Instead of appending `ai_message` / `ToolMessage` objects to a `messages` list:
```python
scratchpad += f"{output}\nObservation: {observation}\nThought:"
```
Every iteration sends `prompt + scratchpad` as a single string so the model sees all prior Thoughts, Actions, and Observations and continues from the next `Thought:`.

---

## Example Trace

For `"What is the price of a laptop after applying a gold discount?"`:

1. **Iteration 1**
   - Model outputs: `Thought` → `Action: get_product_price` → `Action Input: laptop` (stops before `\nObservation`)
   - Python runs: `get_product_price("laptop")` → `1299.99`
   - Appends `\nObservation: 1299.99\nThought:` to `scratchpad`
2. **Iteration 2**
   - Model outputs: `Thought` → `Action: apply_discount` → `Action Input: 1299.99, gold` (stops before `\nObservation`)
   - Python runs: `apply_discount("1299.99", "gold")` → `float("1299.99")` → `1000.99`
   - Appends `\nObservation: 1000.99\nThought:` to `scratchpad`
3. **Iteration 3**
   - Model outputs: `I now know the final answer\nFinal Answer: ... $1000.99 ...`
   - Regex matches `Final Answer:` and returns it.

---

## Comparison Across Branches

| Aspect | `project/AgentLayer1` | `project/AgentRaw` | `project/ReAct` |
|---|---|---|---|
| Framework | LangChain (`init_chat_model`, `@tool`) | Raw `ollama` SDK | Raw `ollama` SDK + `re` / `inspect` |
| Tool schema | Auto-generated by `@tool` | Manual JSON schema (`tools_for_llm`) | Plain text in prompt via `inspect.signature` |
| LLM API | `llm.bind_tools(tools).invoke()` | `ollama.chat(..., tools=tools_for_llm)` | `ollama.chat(..., options={"stop": ["\nObservation"]})` |
| Tool call parsing | Structured `ai_message.tool_calls` (dict) | Structured `tool_call.function.*` | Fragile regex (`re.search`) on raw text |
| Arg types | Typed via schema | Typed JSON dict | Raw strings split on `,` (must cast, e.g. `float(price)`) |
| Conversation state | `messages` list (`System`/`Human`/`AI`/`ToolMessage`) | `messages` list (dicts) | Single growing `scratchpad` string |
| Tracing | `@traceable` + LangChain | Manual `@traceable` | Manual `@traceable` |

---

## Limitations / Gotchas to Keep in Mind

- **Fragile formatting:** If the model deviates from `Action:` / `Action Input:` format, the loop breaks immediately instead of retrying.
- **Single-line `Final Answer`:** `r"Final Answer:\s*(.+)"` doesn't use `re.DOTALL`, so a multi-line answer is truncated at the first newline.
- **Naive comma splitting:** `tool_input_raw.split(",")` breaks if an argument itself contains a comma.
- **No keyword-arg mapping:** Calls `tools[tool_name](*args)` positionally, so if the LLM swaps argument order (even with `key=value`), the wrong values get passed.
- **Prompt grows each turn:** Resending `prompt + scratchpad` works for short loops but hits context limits on long ones.
- **Leftover comments/labels in `main.py`:** Line 15 says `# --- Tools (LangChain @tool decorator) ---` (uses `@traceable`, not `@tool`), and `__main__` still prints `"Hello LangChain Agent (.bind_tools)!"`.

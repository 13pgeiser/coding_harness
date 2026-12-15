Implement compaction support.

Resources:
- https://developers.openai.com/api/docs/guides/compaction
- https://developers.openai.com/api/reference/resources/responses/methods/compact/

Compaction is a really difficult topic. Make sure it's deeply tested.

1. Add command line argument to override max_context_length. The final
   value is of course min(provide_value, model_value_found).

2. Add a global variable TOOL_OUTPUT_MAX_TOKEN=16384, integrate tiktoken and
   make sure that all output passed to the model is below this limit (
   read_file, run_shell, ...)

3. Implement server side compaction. Set compact_threshold to 80% of the
   Max context size.

4. Implement /compact command for manual compaction.

Update AGENTS.md and README.md if needed.
Commit your changes when you're done.

Below, 2 examples. Dunno if they help:

--------------------------------------------------------------------------------------------------

from openai import OpenAI

client = OpenAI()
MODEL = "gpt-5.4"  # Also supports gpt-6.x, gpt-5.x, and o-series

def prune_before_compaction(history: list) -> list:
    """Drop items prior to the most recent compaction item to save payload size."""
    for i in range(len(history) - 1, -1, -1):
        item = history[i]
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        if item_type == "compaction":
            return history[i:]
    return history

conversation = [
    {"role": "user", "content": "Initialize deployment tracking for cluster-alpha."}
]

# Example multi-turn loop
for user_prompt in ["Add 3 PostgreSQL nodes.", "Summarize current state."]:
    conversation.append({"role": "user", "content": user_prompt})

    response = client.responses.create(
        model=MODEL,
        input=conversation,
        store=False,  # ZDR-compatible stateless mode
        context_management=[
            {
                "type": "compaction",
                "compact_threshold": 50_000,  # Trigger at 50k tokens (min: 1000)
            }
        ],
    )

    # 1. Append all returned output items (messages, reasoning, tool calls, compaction)
    conversation.extend(response.output)

    # 2. Drop items prior to the compaction item if server-side compaction occurred
    conversation = prune_before_compaction(conversation)

    print(response.output_text)

--------------------------------------------------------------------------------------------------

from openai import OpenAI

client = OpenAI()
MODEL = "gpt-5.4"
TOKEN_LIMIT = 60_000

conversation = [
    {"role": "user", "content": "Analyze the repository architecture."}
]

def run_turn(user_message: str):
    global conversation
    conversation.append({"role": "user", "content": user_message})

    response = client.responses.create(
        model=MODEL,
        input=conversation,
        store=False,
    )
    conversation.extend(response.output)

    # Check token usage and compact manually if over budget
    if response.usage and response.usage.input_tokens > TOKEN_LIMIT:
        compacted = client.responses.compact(
            model=MODEL,
            input=conversation,
        )
        # Replace the entire local history with the compacted output window
        conversation = list(compacted.output)

    return response.output_text

--------------------------------------------------------------------------------------------------

"""The agent loop."""

import json

from coding_harness.tools import execute_tool, tools


# 3. The Agent Loop
def run_agent(client, model, task: str, max_steps: int = 50):
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent. Use the provided tools to write, test, and debug code until the user's task is fully verified.",
        },
        {"role": "user", "content": task},
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
        )

        msg = response.choices[0].message
        messages.append(msg)

        # If the model didn't call a tool, it's finished and replying to the user
        if not msg.tool_calls:
            print(f"\n[Done]: {msg.content}")
            return

        # Execute every tool the model requested
        for tool_call in msg.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)
            print(f"[Step {step + 1}] Calling {func_name}({func_args})")

            result = execute_tool(func_name, func_args)

            # Feed the tool output back into the conversation history
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                }
            )

    print("\n[Stopped]: Reached maximum steps.")


def resolve_model(client, model):
    """If no model was given, use the first model the proxy can provide."""
    if model is not None:
        return model
    try:
        models = client.models.list()
        if models.data:
            return models.data[0].id
    except Exception as e:  # noqa: BLE001 - any proxy failure should fall back
        print(f"Could not list models from proxy ({e}); falling back to 'local'.")
    return "local"

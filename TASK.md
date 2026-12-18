# Goal is to implement client side compaction.

## Architecture of Client-Side Compaction

Instead of passing an infinitely growing messages list to
client.chat.completions.create(), intercept the history
before each request:

1. Measure Token Budget. Use the proxy token values or if unavailable,
   Estimate the current token count of your message history
   using tiktoken. Trigger compaction when usage hits 80% of your
   local model’s context window or when remaining available token count
   < 24000.

2. Protect Critical Context. Never compact the system prompt,
   the initial user goal, or the most recent N turns (default 4)
   so the model retains immediate conversational continuity.

3. Prune Heavy Tool Outputs First. Before spending compute on LLM
   summarization, truncate or strip verbose outputs from old
   tool/function calls (e.g., keeping only the head and tail of
   large logs or JSON payloads).

4. Summarize Older Turns. Send the middle slice of older messages to
   your local model in a separate, stateless completion call to
   generate a structured checkpoint summary (capturing goals,
   decisions, constraints, and unresolved tasks).

5. Replace History. Swap out the summarized messages with a single
   system or user summary message, leaving
   [system_prompt, summary_message, *recent_messages].

To achieve this, you will have to store the exchanges in a session file
as a list, tagging each operation with it's type. Include where you've
triggered the compaction as multiple compaction could happen during a
whole session. Only the events between the last compaction (or the start
if no compaction did happen) and now should be processed for the next
compaction.

It's maybe worth, to ease testing of the algorith, to add a new
parameter, --max-context that sets the maximum context to min(given
value, model value).

## Key Caveats for Local Models

• Keep tool call pairs intact. If you use function calling,
  ensure your KEEP_RECENT_MESSAGES slice boundary does not split an
  assistant tool_calls message from its corresponding tool
  response message—most local inference servers (like llama.cpp)
  will throw a template formatting error on orphaned tool messages.

• Watch out for KV-cache invalidation. Replacing messages at the start
  of the conversation invalidates the prompt prefix cache on local
  engines, causing a one-time latency spike on the turn immediately
  following compaction. Setting your threshold around 80% avoids
  compacting too frequently.
• Using the OpenAI Agents SDK. If you are building with openai-agents
  rather than the raw openai client, do not use
  OpenAIResponsesCompactionSession (which calls OpenAI's cloud
  endpoint). Instead, wrap your Session with a custom session class or
  a community wrapper like openai-agents-context-compaction to handle
  sliding windows and summarization locally.

## Compaction prompt

COMPACTION_SYSTEM_PROMPT = """You are a context compaction engine. Your job is to merge a previous state summary with new conversation turns into an updated, high-density state checkpoint.

STRICT RULES:
1. Preserve exact identifiers: keep all file paths, function names, variable names, CLI commands, URLs, and exact error messages verbatim.
2. Separate facts from plans: clearly distinguish between actions already completed and actions still pending.
3. Retain user constraints: never drop formatting rules, library preferences, or negative constraints (e.g., "do not use X").
4. Eliminate noise: remove greetings, apologies, raw stack traces (keep only the root error line), and superseded attempts.
5. Output ONLY the markdown structure below. Do not add conversational intro or outro text.

REQUIRED OUTPUT FORMAT:
## Primary Goal
[1-2 sentences describing the user's overarching objective]

## Constraints & Preferences
- [Explicit rules, tech stack choices, or boundaries set by the user]

## Completed Actions & Decisions
- [Factual bullet points of what has been built, decided, or verified, including exact file/function names]

## Current State & Artifacts
- [Active files, key data structures, or configuration values currently in play]

## Unresolved Issues & Next Steps
- [Open bugs, pending questions, or the immediate next step to take]
"""

Integrating Rolling Updates in Python

When calling your compaction prompt, pass the existing checkpoint
(if one exists) as input alongside the newly dropped turns:

python
def update_checkpoint(previous_summary: str | None, new_turns: list[dict]) -> str:
    transcript = "\n".join(
        f"{m['role'].upper()}: {m.get('content', '')}" for m in new_turns
    )
    
    user_payload = (
        f"### PREVIOUS CHECKPOINT:\n{previous_summary or 'None (First compaction)'}\n\n"
        f"### NEW CONVERSATION TURNS TO MERGE:\n{transcript}"
    )

    response = client.chat.completions.create(
        model=MODEL,
        temperature=0.0,  # Keep deterministic to prevent creative drift
        messages=[
            {"role": "system", "content": COMPACTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_payload},
        ],
    )
    return response.choices[0].message.content

# TASKS

1. Implement client side compaction. [system_prompt, summary_message,
   *recent_messages]. Remember, system_prompt is defined in main.py:843-862.
   Make sure to add many tests to check for corner cases. It would be
   nice to display the complete compaction summary in a rich box (choose
   a color not yet used) so that the user understand what's happening.
   Moreover, I guess that wen compaction is triggered, the action window
   in guard.py should be cleared as we restart "fresh".

2. Delete TASK.md
3. Run "make check" and fix everything
4. Update AGENTS.md if needed
5. Commit your changes when everything is ready.

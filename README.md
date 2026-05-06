# Take-home Referral Inbox Triage Agent

Rathen than rule-based, I made an agent that uses an LLM at runtime for Cedar Kids Therapy's inbox triage, First, it takes in the inbox items from the data folder and then uses Anthropic to extract and classify the messy messages. After that, based on the LLM's recommendation, I call the provided auditable tools and a sorted human-reviewable action plan is written in `output.json`.

I decided to chose the LLM way since it is more versatile for extracting and processing text. That said, I still added determistic guardrails (discussed later) to make sure that the LLM output isn't blindly trusted. 

## How to run

Install dependencies:

```bash
npm install
```

Make Anthropic API key as an environment variable:

```bash
export ANTHROPIC_API_KEY="your-key-here"
```

Run the agent:

```bash
npm run triage -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
```

Validate the generated output and trace:

```bash
npm run validate -- --input data/inbox.json --output output.json --trace .trace/tool-calls.jsonl
```

The same commands work with the starter defaults:

```bash
npm run triage
npm run validate
```
As given in the instructions, the agent is implemented in `src/agent.ts`.

## Stack and runtime

- TypeScript, Node LTS, npm
- Anthropic SDK: `@anthropic-ai/sdk`
- Runtime model: `claude-sonnet-4-20250514`
- API key: `ANTHROPIC_API_KEY`
- Validation: provided `src/validate.ts` and `schema/output.schema.json`

## Architecture

`index.ts` remains the entrypoint where it parses CLI paths, configures the trace, reads the inbox, calls `runAgent(inbox)`, wraps results with `buildBatchOutput(items)`, and writes `output.json`.

Each inbox item is processed sequentially, so every tool call is linked to the correct item in `.trace/tool-calls.jsonl`.

For every item, the following is carried out:

1. LLM extraction/classification: Anthropic returns JSON with classification, urgency, extracted intake facts, missing info, suggested tool intents, draft intent, and rationale.
2. Validation and guardrails: TypeScript validates enum values and schema-compatible fields, then applies deterministic overrides for safeguarding, same-day scheduling, clinical advice safety, and missing-paperwork cleanup.
3. Tool orchestration: the agent calls the provided tools based on LLM recommendation
4. Output assembly: the final `ItemOutput` is built from guarded triage state and real tool results. `tools_called` is populated only from `getToolCallsForItem(item.id)` and passed through.

Safety and workflow rules are purposefully made deterministic:

- Safeguarding language forces `classification: "safeguarding"` and `urgency: "P0"`.
- Same-day cancellation or reschedule forces `urgency: "P1"` unless already `P0`.
- Clinical-advice replies use safe operational templates and do not provide clinical advice.
- Out-of-network or expired insurance blocks slot holds.
- Slot holds are pending-review only; the agent does not schedule appointments.
- Replies are drafted only; the agent does not send messages.
- Every output item requires human review.

## Failure modes and production eval

Known prototype risks:

- If the LLM does not work, there is not fallback triage option. Ideally, there could be a rule-based option in the background.
- The LLM can miss safety signals. Deterministic guardrails scan the original message for harm, abuse, neglect, unsafe caregiving, and similar terms before final urgency is set.
- The LLM can over-escalate routine work. The code defaults normal intake, billing, scheduling, and clinical-review workflows to `P2` unless facts justify `P0` or `P1`.
- Production would need a broader eval suite and reviewer-feedback loop considering there could be words not familar to the guardrails. 
- The mock tools are deterministic stubs. Production would need real patient matching, benefits checks, provider availability, and retry/error handling.

With the output, some metrics to track are schema validity, trace completeness, classification accuracy, urgency accuracy (P0 false negatives and P0/P1 false positives), missing-info recall, tool appropriateness, draft safety, and human reviewer correction rate.

## What I chose not to build, and why

- The system does not have a completely rule-based logic. Using a set of rules for the task might miss nuances that LLMs can pick up and can be overly complicated. 
- No auto-send messaging. The agent only uses `draft_message`. This prevents generating and sending emails for critical cases that might lead to extremely negative consequences. 
- No appointment scheduling. The agent may find or hold a slot for review, but staff must schedule.

## What I would do with another 4 hours

- Add a small internal schema validator for the LLM response to ensure JSON output is appropriate before guardrails.
- Add synthetic eval fixtures for hidden-style variants.
- Inlude confidence and ambiguity notes for reviewers, so the process isn't just a blackbox.
- There can be stronger duplicate patient handling for guardian/name mismatches.
- Once scaling beyond synthetic data, cloudwatch logging can be added for better understanding lifecycle for each item.

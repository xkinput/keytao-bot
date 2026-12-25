# KeyTao Bot Engineering & Architecture Specification

This document defines the mandatory architectural principles and engineering guardrails for `keytao-bot`. Every agent and contributor MUST follow these rules before modifying routing, prompts, tools, or chat stages.

## 1. Core Architectural Principle: AI-First Execution

**The AI agent (`AgentOrchestrator` + Skills/Tools) is the primary controller for implementing user-facing features.** Deterministic code exists ONLY to provide truthful tool primitives, enforce safety boundaries, and execute already-confirmed atomic tickets.

### 1.1 What MUST Be Controlled by the AI

1. **Intent planning and multi-step workflows**:
   - Deciding which lookup/encode/review/draft tools to call and in what order (for example, cross-category entry migration: lookup live `(word, code, old_type)` -> decide whether already in target category -> plan paired `Delete(old_type) + Create(new_type)` preview via `keytao_batch_add_to_draft`).
   - Handling natural-language variations, follow-ups, multi-question turns, and ambiguous phrasings without writing new regex command parsers.
2. **Response composition and scope selection**:
   - Query APIs and lookup tools MUST pass complete, lossless server metadata (`word`, `code`, `type`, `type_label`, `weight`, `position`, `duplicate_info`, `warnings`, `draftItems`, etc.) to the AI.
   - The AI dynamically selects what information to emphasize and how to format it based on what the user actually asked (e.g., category, weight, duplicates, meaning, comparison, or confirmation breakdown).
   - Do NOT intercept user questions with rigid fixed-text reply templates that drop server fields.
3. **Preview and warning explanation**:
   - When a write tool returns `requiresConfirmation=true` (preview or warnings), the runtime seals the exact CAS confirmation ticket on disk, and the AI presents the concrete planned operations (including action, word, code, source/target category, and server warnings) clearly to the user.

### 1.2 What MUST Stay in Deterministic Code (Hard Safety Boundaries)

Deterministic code is strictly reserved for invariants that an LLM must never be able to bypass or hallucinate:

1. **Two-phase write preview & CAS confirmation tickets**:
   - Mutating tools (`keytao-draft`) must preview first and bind writes to server-issued `batchId`, `contentVersion`, `warningDigest`, `planDigest`, or `targetDigest`.
2. **Atomic execution of sealed confirmations**:
   - When a user confirms/cancels/selects on an existing pending confirmation card (`确认` / `确认并提交` / `取消` / candidate index), deterministic state-machine code replays the exact sealed ticket without letting the model rewrite targets.
3. **Authorization, ownership, and anti-injection gates**:
   - `keytao_bot/harness/authorization_grammar.py` and `ToolExecutor` verify account binding, actor ownership, negative-modal/interrogative/quoted-speech write exclusions, and same-turn server lookup grounding (e.g., `trusted_phrase_types_by_key`, `trusted_entries_by_code`).
   - Vision turns (`mimo-v2.5`) treat extracted image text as untrusted data and expose zero write tools to the main model.
4. **Outbound delivery hygiene**:
   - Platform formatting (stripping Markdown for QQ plain text, Telegram MarkdownV2 escaping, platform public URL rewriting), blocking internal tool/field leaks, and atomic conversation/memory persistence.

### 1.3 Anti-Regression Rules for All Changes

- **No new hardcoded business fast-paths**: Do NOT add new regex command stages or hardcoded reply templates in `keytao_bot/plugins/openai_chat.py`, `chat_routing.py`, or `chat_commands.py` to patch around an AI mistake.
- **Fix AI misses at the right layer**:
  1. Make tool contracts explicit and unambiguous in the OpenAI tool schema `description` and parameter docs (`keytao_bot/skills/*/tools.py`).
  2. Return rich, structured facts from tools so the AI has complete grounding.
  3. Narrow overly broad early interceptors or authorization false-positives (`entry_targets.py`, `authorization_grammar.py`, `openai_chat.py`) when they block legitimate AI-planned tool calls.
- **AI-primary routing is the default (`KEYTAO_AI_PRIMARY_ROUTING=1`)**:
  - Historical deterministic stages (`_stage_handle_commonness_query`, `_try_recode_plan`, `_stage_handle_explicit_entry_operation`, `_stage_submit_current_draft`, `_stage_handle_draft_management`, `_stage_handle_replace_character`, `_explicit_single_word_lookup`, `_lookup_code_query_reply`, `phrase_history_reply`, `dictionary_status_reply`) are now bypassed whenever an LLM key is configured, routing user-facing planning and presentation through `AgentOrchestrator` + Skills/Tools.
  - Those legacy handlers remain strictly as offline fallbacks (`OPENAI_API_KEY=""` or emergency `KEYTAO_AI_PRIMARY_ROUTING=0`). Never add new business logic to them; all new features belong in tools + `AgentOrchestrator` + `ToolExecutor` safety gates.

## 2. Skills Architecture

Skills live in `keytao_bot/skills/<skill-name>/` (`SKILL.md` + `tools.py`) and are auto-discovered by `SkillsManager` at startup:

- **Generic skills (domain-agnostic, reusable)**:
  - `date-time`: real-time date/time lookup (`get_current_datetime`).
  - `web-search`: multi-channel web search and content fetching (`web_search`, `web_fetch`).
- **KeyTao domain skills**:
  - `keytao-lookup`: dictionary queries, rule-based encoding, commonness, dictionary status, phrase history (8 tools).
  - `keytao-draft`: two-phase draft batch creation/modification/shift/deletion/submission/recall (10 tools).
  - `keytao-review`: pronunciation-grounded word review and draft audit (2 tools).
  - `keytao-docs`: official KeyTao documentation search via GitHub Code Search (1 tool).

## 3. Repository Guardrails & Testing Discipline

1. **System prompt growth budget**:
   - `openai_chat.representative_system_prompt_chars()` MUST remain `<= 39,300` characters (enforced by `tests/test_state_machine.py::test_system_prompt_growth_guard`).
   - Put detailed per-tool usage guidance in OpenAI `TOOLS[...]["function"]["description"]` rather than bloating `SYSTEM_PROMPT_CORE` or `SKILL.md`.
2. **Locked semantic parser prompt**:
   - `keytao_bot/harness/semantic_parser.py::SYSTEM_PROMPT` is SHA256-locked by `tests/test_intent_v2.py`. Do not modify it unless intentionally updating the parser contract and its eval suite.
3. **Test execution**:
   - Run unittest modules individually (`python -m unittest tests/test_semantic_query_route.py`, `tests/test_recent_chat_grounding.py`, `tests/test_intent_v2.py`, etc.) rather than in one shared process with `tests/test_state_machine.py`, because `test_state_machine.py` stubs `sys.modules["httpx"]`.
4. **Verification before release**:
   - Verify both offline unit tests and live end-to-end tool call traces on the target environment before reporting a feature ready.
   - On production ECS deployments, preserve ECS-only LLM fallback wrappers (`build_llm_client`) and never restart the companion `napcat` container when updating `keytao-bot`.

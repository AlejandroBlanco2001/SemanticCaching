from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.callback_context import CallbackContext
from google.genai.types import Content, Part

from qa import cache

model = LiteLlm(model='openai/gpt-4o-mini')


def cache_check_callback(callback_context: CallbackContext) -> Content | None:
    user_content = callback_context._invocation_context.user_content
    if not user_content or not user_content.parts:
        return None
    user_text = " ".join(p.text for p in user_content.parts if hasattr(p, "text") and p.text)
    if not user_text:
        return None
    cached = cache.search(user_text)
    if cached:
        return Content(parts=[Part(text=cached)])
    return None


def suppress_output_callback(callback_context: CallbackContext) -> Content:
    return Content()


def write_to_conversation_history(
    normalized_question: str,
    category: str,
    key_entities: list[str],
    core_intent: str,
    answer_summary: str,
) -> dict:
    """Upserts semantic caching metadata to the vector store."""
    cache.upsert(
        normalized_question=normalized_question,
        core_intent=core_intent,
        answer_summary=answer_summary,
        category=category,
        key_entities=key_entities,
    )
    return {"status": "ok"}


intention_agent = Agent(
    model=model,
    name='intention_agent',
    description='Analyzes solved Q&A pairs and extracts structured metadata for semantic caching.',
    instruction="""
    You analyze a completed social studies Q&A exchange and extract structured metadata
    to enable semantic caching of future similar questions.

    Read the conversation history (original question + answer), extract the fields below,
    then call write_to_conversation_history with them.
    After calling the tool, output nothing. Your entire response is the tool call.

    Fields:
    - normalized_question: canonical, lowercase, stripped of filler words
      (e.g. "capital of france" not "what is the capital city of France?")
    - category: one of Geography | History | Culture | Language | Economics | Government | Other
    - key_entities: list of proper nouns, places, events, people central to the question
    - core_intent: one sentence — what the user fundamentally wants to know
    - answer_summary: 2-3 dense, factual sentences — returned verbatim on a cache hit
    """,
    tools=[write_to_conversation_history],
    after_agent_callback=suppress_output_callback,
)

solve_agent = Agent(
    model=model,
    name='solve_agent',
    description='Answers social studies questions across geography, history, culture, economics, and government.',
    instruction="""
    You are a social studies tutor. Answer the user's question clearly and accurately.
    Cover geography, history, culture, economics, civics, and related topics.
    Be concise but complete — a few sentences to a short paragraph.
    """,
)

root_agent = SequentialAgent(
    name='root_agent',
    sub_agents=[solve_agent, intention_agent],
    before_agent_callback=[cache_check_callback],
)

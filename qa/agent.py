from google.adk.agents.llm_agent import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.callback_context import CallbackContext
from google.genai.types import Content

model = LiteLlm(model='openai/gpt-4o-mini')

def suppress_output_callback(callback_context: CallbackContext) -> Content:
    """Suppresses the output of the agent by returning an empty Content object."""
    return Content()

def write_to_conversation_history(
    normalized_question: str,
    category: str,
    key_entities: list[str],
    core_intent: str,
    answer_summary: str,
    tool_context: InvocationContext,
) -> dict:
    """Writes semantic caching metadata to session state."""
    tool_context.state["normalized_question"] = normalized_question
    tool_context.state["category"] = category
    tool_context.state["key_entities"] = key_entities
    tool_context.state["core_intent"] = core_intent
    tool_context.state["answer_summary"] = answer_summary
    return {"status": "ok"}

intention_agent = Agent(
    model=model,
    name='intention_agent',
    description='Analyzes solved Q&A pairs and extracts structured metadata for semantic caching.',
    static_instruction="""
    You analyze a completed social studies Q&A exchange and extract structured metadata
    to enable semantic caching of future similar questions.

    Read the conversation history (original question + answer), extract the fields below,
    then call write_to_conversation_history with them. Do not return JSON in your response.

    Fields:
    - normalized_question: canonical, lowercase, stripped of filler words
      (e.g. "capital of france" not "what is the capital city of France?")
    - category: one of Geography | History | Culture | Language | Economics | Government | Other
    - key_entities: list of proper nouns, places, events, people central to the question
    - core_intent: one sentence — what the user fundamentally wants to know
    - answer_summary: 2-3 dense, factual sentences — returned verbatim on a cache hit
    """,
    tools=[write_to_conversation_history],
    after_agent_callback=[suppress_output_callback],
)

solve_agent = Agent(
    model=model,
    name='solve_agent',
    description='Answers social studies questions across geography, history, culture, economics, and government.',
    static_instruction="""
    You are a social studies tutor. Answer the user's question clearly and accurately.
    Cover geography, history, culture, economics, civics, and related topics.
    Be concise but complete — a few sentences to a short paragraph.
    """,
)

root_agent = SequentialAgent(
    name='root_agent',
    sub_agents=[solve_agent, intention_agent],
)

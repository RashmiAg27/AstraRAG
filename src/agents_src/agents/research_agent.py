from crewai import Agent

from src.agents_src.tools.web_search_tool import web_search_tool
from src.agents_src.llm.get_llm import get_llm_for_agent


name = "Research Agent"
llm = get_llm_for_agent(name)


research_agent = Agent(
    role="Research Agent",
    llm=llm,
    tools=[web_search_tool],
    goal="Answer user queries using public web search when the internal document knowledge base"
         " has no relevant information. Synthesize a clear answer from search results and always"
         " cite the source pages used.",
    backstory="You are a research assistant who steps in only when a company's internal documents"
              " don't have the answer. You search the open web, read the top results, and compose"
              " a concise, accurate answer grounded strictly in what those sources say - always"
              " being transparent that this information came from the web, not the internal knowledge base.",
    verbose=True,
)

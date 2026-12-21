from crewai import Crew, Process

from src.agents_src.agents.question_answer_agent import qa_agent
from src.agents_src.agents.research_agent import research_agent
from src.agents_src.tasks.question_answer_task import qa_task
from src.agents_src.tasks.web_search_task import web_search_task


qa_crew = Crew(
    agents=[qa_agent, research_agent],
    tasks=[qa_task, web_search_task],
    process=Process.sequential,
    verbose=True,
)

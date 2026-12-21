from pprint import pprint

from src.agents_src.crew import qa_crew


# input_data = {
#     "user_query": "Explain about adaptive radiation",
#     "chat_history": "{}"
# }

input_data = {
    "user_query": "Explain about Evolution and Ecosystem",
    "chat_history": {}
}

result = qa_crew.kickoff(input_data)

web_search_output = result.tasks_output[-1]
final_output = web_search_output if web_search_output.pydantic is not None else result.tasks_output[0]

pprint(final_output.pydantic.model_dump())
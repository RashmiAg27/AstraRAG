import logging
from src.agents_src.crew import qa_crew, web_crew
from src.agents_src.routing.similarity_router import choose_route

logger = logging.getLogger(__name__)


def get_answer(chat_history: list) -> dict:
    logger.info(f"Received chat_history: {chat_history}")
    # get the last message in the chat_history as user_query
    last_user_message = chat_history[-1]
    user_query = last_user_message["content"]
    logger.info(f"Extracted user_query: {user_query}")
    # Remove the last user message from chat_history
    history_without_last = chat_history[:-1]
    input_data = {
        "user_query": user_query,
        "chat_history": history_without_last,
    }
    logger.debug(f"Input data for qa_crew: {input_data}")
    # Cosine similarity between the query and the document store decides the agent.
    route, score = choose_route(user_query, history_without_last)
    if route == "web":
        result = web_crew.kickoff(input_data)
        final_output = result.tasks_output[-1]
    else:
        result = qa_crew.kickoff(input_data)
        # web_search_task only runs when qa_task found nothing - if it was skipped,
        # its pydantic output is None, so fall back to qa_task's own result instead.
        web_search_output = result.tasks_output[-1]
        final_output = web_search_output if web_search_output.pydantic is not None else result.tasks_output[0]

    result_dict = final_output.pydantic.model_dump()
    result_dict["route"] = route
    result_dict["similarity_score"] = round(score, 4)
    logger.info(f"Result from crew: {result_dict}")
    return result_dict


# Example usage
# sample_chat_history = [
#     {"role": "user", "content": "What is Evolution?"},
#     {"role": "assistant", "content": "Evolution is the scientific theory describing how all life forms on Earth change over successive generations through alterations in their genetic material, leading to the diversity of life seen today. This process involves changes in an organism's genetic makeup (genome), which result from processes like mutation and are influenced by natural selection, where individuals with advantageous traits for their environment leave more offspring."},
#     {"role": "user", "content": "Explain in detail"}
# ]
# response = get_answer(sample_chat_history)
# print(response)
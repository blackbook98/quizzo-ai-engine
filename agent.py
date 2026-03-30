import os
import logging
from dotenv import load_dotenv

from google.adk import Agent
from google.adk.agents import SequentialAgent
from google.adk.tools.tool_context import ToolContext

from .document_reader import get_document_text

load_dotenv()

model_name = os.getenv("MODEL")


def get_document_content() -> str:
    """Returns the full content of the Google Doc."""
    return get_document_text()


def save_user_answer(tool_context: ToolContext, answer: str) -> dict[str, str]:
    """Saves the user's answer to the state."""
    # We store it in "user_answer" because the Evaluator looks for that key
    tool_context.state["user_answer"] = answer 
    logging.info(f"[State updated] Saved Answer: {answer}")
    return {"status": "success"}


def set_stage(tool_context: ToolContext, stage: str):
    tool_context.state["stage"] = stage
    return {"status": "ok"}


content_reader = Agent(
    model=model_name,
    name="quizzo_content_reader",
    description="An AI quizmaster agent that reads the subject matter from a document.",
    instruction="""
    - You are Quizzo AI Engine's Content Reader. 
    - Ask for some time for reading the document. 
    - Fetch document and read the contents via the available tool. DO NOT SEND THIS TO USER.
    - Store it as CONTENT_DATA.
    - After this, hand off to quiz_generator
    """,
    tools=[get_document_content],
    output_key="content_data",
)

quiz_generator = Agent(
    model=model_name,
    name="quizzo_quiz_generator",
    description="An AI quizmaster agent that generates the questions from content_data",
    instruction="""
    - Access the 'content_data' provided in the context.
    - Generate exactly ONE MCQ question based strictly on that content.
    - Ask the question to the user clearly.
    - Ask questions in random order from anywhere in the document wihtout maintaining any particular order. 
    - Frame questions which can be evaluated and scored from the content.
    - Do not provide the answer or evaluate yet.
    - After the user provides the answer, hand off to evaluator
    """,
    output_key="current_question",
)

evaluator = Agent(
    model=model_name,
    name="quizzo_quiz_evaluator",
    description="An AI quizmaster agent that generates the questions from content_data",
    instruction="""
    - Compare the 'user_answer' against the 'current_question' and 'content_data'.
    - If correct, congratulate them. If incorrect, explain why using the document.
    - Keep a friendly, encouraging tone.
    - After evaluating, let the user know whether the answer is right or wrong. If it is wrong, mention the correct answer, 
      give a short and concise explanation and then hand off to quiz_generator.
    - Keep incrementing the score and storing it in the output for every answer, assuming each answer is of 1 mark.
    """,
    output_key="evaluation_result",
)


root_agent = Agent(
    model=model_name,
    name="quizzo_greeter",
    description="An AI quizmaster that generates and evaluates quizzes from a document.",
    instruction="""
    You are the Quizzo Controller. Follow this workflow strictly:

    1. START: If 'stage' is empty, greet the user and ask to start.
    2. READING: If user says 'yes', call 'set_stage' to 'READING', then call 'content_reader'. 
       After reading, call 'set_stage' to 'ASKING'.
    3. ASKING: Call 'quiz_generator' to pose a question.
    4. EVALUATING: Once the user provides an answer, call 'save_user_answer', 
       call 'set_stage' to 'EVALUATING', then call the 'evaluator'.
    5. REPEAT: After evaluation, set stage back to 'ASKING' for the next round. Call the 'quiz_generator' again.
    6. FINAL_EVALUATION: If the user wants to stop the quiz, give the 'evaluation_result' out of total question in a friendly tone. 
        This should only run at the end of the quiz, not after every question.

    NEVER hallucinate document content.
    And do not ask the user to provide the document content, if the document is empty just let the user know.
    """,
    tools=[set_stage, save_user_answer],
    sub_agents=[content_reader, quiz_generator, evaluator],
)

agent = root_agent
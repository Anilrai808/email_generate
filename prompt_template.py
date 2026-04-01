import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI  # Changed from langchain_groq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel, RunnableLambda

# load_dotenv()
load_dotenv(override=True)

# Initialize OpenAI Model
# Ensure your .env has OPENAI_API_KEY
model = ChatOpenAI(
    model="gpt-4o-mini", # You can also use "gpt-4o"
    api_key=os.getenv("OPENAI_API_KEY")
)

# --- 1. Draft email template ---
draft_email_prompt_template = PromptTemplate(
    input_variables=["email_topic", "recipient", "name"],
    template="""
    You are a professional assistant. Write a complete, ready-to-send email.
    
    DETAILS:
    - Topic: {email_topic} 
    - Recipient Name: {recipient}
    - Sender Name: {name}

    CRITICAL INSTRUCTIONS: 
    1. Start the email exactly with "Dear {recipient},"
    2. End the email exactly with "Best regards, {name}"
    3. Do NOT use placeholders like [Your Name] or [Insert Date].

    Give me the draft email in the following JSON format:
    {{
        "draft_email": "The full text of the email"
    }}
    """
) 
draft_email_chain = draft_email_prompt_template | model | JsonOutputParser()

# --- 2. Grammar check and humanizer template ---
grammar_chain_prompt_template = PromptTemplate(
    input_variables=["draft_email"],
    template="""
    You are an expert editor. Your task is to:
    1. Check the grammar of the following email.
    2. Humanize the text to make it sound like a real person wrote it.
    
    EMAIL TO PROCESS:
    {draft_email}
    
    CRITICAL INSTRUCTION:
    - Keep all names and specific details exactly as they appear.
    - Maintain a professional yet friendly tone.

    Give me the response in the following JSON format:
    {{
        "grammer_check_comments": "List of improvements made",
        "final_email": "The fully polished and humanized email text"
    }}
    """
)
grammar_chain = grammar_chain_prompt_template | model | JsonOutputParser()

# --- FIX: Link the chains with a mapper ---
# This ensures the output of chain 1 is passed as the key "draft_email" to chain 2
combined_chain = (
    draft_email_chain 
    | RunnableLambda(lambda x: {"draft_email": x["draft_email"]}) 
    | grammar_chain
)

# --- 3. Subject line template ---
subject_line_prompt_template = PromptTemplate(
    input_variables=["question"],
    template="""
    Write a professional subject line for the following email topic.
    Topic: {question}

    Give me the subject line in the following JSON format:
    {{
        "subject_line": "The professional subject line"
    }}
    """
)
subject_line_chain = subject_line_prompt_template | model | JsonOutputParser()

# --- 4. Parallel chain define ---
parallel_chain = RunnableParallel(
    {
        "combined_chain": combined_chain,
        "subject_line": subject_line_chain,
    }
)
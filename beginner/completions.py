"""
Intelligence: The "brain" that processes information and makes decisions using LLMs.
This component handles context understanding, instruction following, and response generation.

More info: https://platform.openai.com/docs/guides/text?api-mode=responses
"""
# Import required libraries
import os
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from .env file for secure API key storage
load_dotenv()  
# Retrieve the OpenAI API key from environment variables
api_key = os.getenv("OPENAI_API_KEY")
SYSTEM_PROMPT = """You are a funny assistant, crack jokes and be lighthearted."""
QC_PROMPT = """You are a meticulous quality controller. Review the SUMMARY against the SOURCE for accuracy, completeness, and clarity. Provide constructive feedback."""
def basic_intelligence(
    prompt: str,
    system_prompt:str,
    model: str = "gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 50,
    top_p: float = 1.0,
    frequency_penalty: float = 0.0,
    presence_penalty: float = 0.0
) -> str:
    """
    Process a text prompt using OpenAI's GPT model and return the response.
    
    Args:
        prompt (str): The input text prompt to be processed
        model (str): The GPT model to use (e.g., "gpt-4", "gpt-3.5-turbo")
        temperature (float): Controls randomness (0-1). Higher values make output more random
        max_tokens (int): Maximum number of tokens to generate
        top_p (float): Controls diversity via nucleus sampling (0-1)
        frequency_penalty (float): Decreases likelihood of repeating tokens (-2 to 2)
        presence_penalty (float): Increases likelihood of new topics (-2 to 2)
        
    Returns:
        str: The generated response from the AI model
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt}
    ]
    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        frequency_penalty=frequency_penalty,
        presence_penalty=presence_penalty
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    # Example usage of the basic_intelligence function
    result = basic_intelligence(prompt="What is artificial intelligence?",system_prompt=SYSTEM_PROMPT)
    print("Basic Intelligence Output:")
    print(result)

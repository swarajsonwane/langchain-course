from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

load_dotenv()


def search(query: str) -> str:
    # This is a mock implementation of a search function.
    # In a real-world scenario, you would integrate with a search engine API.
    return f"Search results for '{query}': [Result 1, Result 2, Result 3]"


def main():
    print("Hello from langchain-course!")
    information = """
    Narendra Damodardas Modi[a] (born 17 September 1950) is an Indian politician who has served as the prime minister of India since 26 May 2014. Modi was the chief minister of Gujarat from 2001 to 2014 and is the Member of Parliament (MP) for Varanasi. He is a member of the Bharatiya Janata Party (BJP) and of the Rashtriya Swayamsevak Sangh (RSS), a right-wing Hindutva paramilitary volunteer organisation. He is India's third-longest-serving prime minister, and the longest-serving prime minister outside the Indian National Congress.[b]
Modi was born and raised in Vadnagar, where he completed his secondary education. He was introduced to the RSS at the age of eight, becoming a full-time worker for the organisation in Gujarat in 1971. Assigned by the RSS to the BJP in 1985, he rose through the party hierarchy and became general secretary in 1998.[c] In 2001, Modi was appointed chief minister of Gujarat and elected to the legislative assembly soon after. His administration is considered complicit in the 2002 Gujarat violence[d] in which over 1,000 people, mostly Muslims, were killed, with many others raped or mutilated.[e] An investigation authorised by the Supreme Court found no evidence to prosecute Modi.[f] While his policies as chief minister were credited for encouraging economic growth, business and investment, his administration was criticised for failing to significantly improve health, poverty and education indices in the state.[g]
    """
    summary_template = """
    given the information {information} about a person, I want you to create:
    1. A short summary
    2. A list of 5 interesting facts about the person.
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",  # or "gemini-4-hydrogen"
        max_retries=5,  # automatically retries if Google hits a brief traffic spike
    )

    # llm = ChatOllama (
    #     model="gemma3:270m",  # or "llama2-13b-chat"
    #     temperature=0.0)
    chain = (
        summary_prompt_template | llm
    )  # here we are using the pipe operator to chain the prompt template and the LLM together
    # first will run the prompt template and then pass the output to the LLM for processing (Left output feeds into the right input)

    response = chain.invoke({"information": information})
    print(response.content)


if __name__ == "__main__":
    main()

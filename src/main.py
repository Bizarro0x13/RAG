from dotenv import load_dotenv
load_dotenv()

from importlib.metadata import version
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

print(f"langchain-core version: {version('langchain-core')}")
print(f"langgraph version: {version('langgraph')}")

PROMPT = "say 'setup complete!' in one word"


def main():
    try:
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        print(f"Response from ChatOpenAI: {llm.invoke(PROMPT)}")
    except Exception as e:
        print(f"ChatOpenAI failed: {type(e).__name__}: {e}")

    try:
        llm_anthropic = ChatAnthropic(model="claude-haiku-5-5")
        print(f"Response from Anthropic: {llm_anthropic.invoke(PROMPT)}")
    except Exception as e:
        print(f"ChatAnthropic failed: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()

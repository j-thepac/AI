

from langchain_groq import ChatGroq
#os.environ["GROQ_API_KEY"]="gsk_0TM0********************** "
llm = ChatGroq(model="openai/gpt-oss-120b",timeout=30,max_retries=1)
print(llm.invoke("Capital of India?").content)

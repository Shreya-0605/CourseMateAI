from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
data=TextLoader("document loaders/notes.txt")
docs=data.load()

template=ChatPromptTemplate.from_messages(
    [("system","You are a helpful assistant that summarizes text."),
     ("human","{data}")
     ])


model=ChatGroq(model="openai/gpt-oss-20b")
prompt=template.invoke({"data":docs[0].page_content})
result=model.invoke(prompt)
print(result.content)
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

vector_store = FAISS.load_local("faiss_index", embeddings,allow_dangerous_deserialization=True)

retriver = vector_store.as_retriever(search_type = "similarity", search_kwargs = {"k":3})

model = ChatGoogleGenerativeAI(
    model = "gemini-3.5-flash-lite"
)

prompt = ChatPromptTemplate(
    [
        (
        "system",
        """Sen teknik konuları anlatan bir eğitim asistanısın.
        Kullanıcının sorusunu sadece sana verilen context içerisindeki bilgileri kullanarak cevapla.
        Context içersinde cevap bulunuyorsa: "Bu bilgi dökümanda bulunmuyor." şeklinde cevap ver."""
        ),
        (
        "human",
        """CONTEXT: {context}
        Soru: {question}"""
        )
    ]
)

output_parser = StrOutputParser()

chain = prompt | model | output_parser

question = "Elektronik kontrol biriminin maksimum çalışma sıcaklığı kaç derecedir?"

documents = retriver.invoke(question)

context = "\n\n".join(document.page_content for document in documents)
response = chain.invoke({"context":context, "question":question})
print(response)
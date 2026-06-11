

import requests
from bs4 import BeautifulSoup

from langchain_openai import ChatOpenAI

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import Chroma

from langchain_core.documents import Document


# ==========================================
# LM STUDIO 설정
# ==========================================

LLM_BASE_URL = "http://localhost:1234/v1"

LLM_MODEL = "local-model"


# ==========================================
# LLM 연결
# ==========================================

llm = ChatOpenAI(
    base_url=LLM_BASE_URL,
    api_key="lm-studio",
    model=LLM_MODEL,
    temperature=0.3
)


# ==========================================
# HuggingFace 임베딩 모델
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 최신 자료 수집
# ==========================================

def collect_latest_data(keyword):

    urls = [
        "https://www.q-net.or.kr",
        f"https://ko.wikipedia.org/wiki/{keyword}"
    ]

    documents = []

    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    for url in urls:

        try:

            print(f"\n[수집 중] {url}")

            response = requests.get(
                url,
                headers=headers,
                timeout=10
            )

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            text = soup.get_text(separator="\n")

            # 너무 짧은 문서는 제외
            if len(text.strip()) > 300:

                documents.append(
                    Document(
                        page_content=text,
                        metadata={"source": url}
                    )
                )

                print("[완료] 데이터 수집 성공")

            else:
                print("[경고] 데이터가 너무 적음")

        except Exception as e:
            print(f"[에러 발생] {e}")

    return documents


# ==========================================
# 벡터 DB 생성
# ==========================================

def create_vector_db(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    split_docs = splitter.split_documents(documents)

    print(f"\n생성된 청크 수: {len(split_docs)}")

    vector_db = Chroma.from_documents(
        documents=split_docs,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )

    return vector_db


# ==========================================
# RAG 검색
# ==========================================

def search_rag(vector_db, query):

    retriever = vector_db.as_retriever(
        search_kwargs={"k": 3}
    )

    docs = retriever.invoke(query)

    context_list = []

    for doc in docs:

        text = doc.page_content[:1200]

        context_list.append(text)

    context = "\n\n".join(context_list)

    return context


# ==========================================
# 메인 실행
# ==========================================

def main():

    print("=" * 50)
    print("관심 분야 기반 자격증 추천 AI")
    print("=" * 50)

    interest = input("\n관심 분야를 입력하세요: ")

    print("\n최신 자료 수집 중...")

    docs = collect_latest_data(interest)

    if len(docs) == 0:
        print("\n수집된 데이터가 없습니다.")
        return

    print("\n벡터 DB 생성 중...")

    vector_db = create_vector_db(docs)

    print("\nRAG 검색 중...")

    rag_context = search_rag(
        vector_db,
        f"{interest} 관련 자격증"
    )

    prompt = f"""
    당신은 자격증 전문 AI입니다.

    사용자의 관심 분야:
    {interest}

    아래 최신 자료를 참고해서 답변하세요.

    최신 자료:
    {rag_context}

    아래 형식으로 자세히 작성하세요.

    1. 추천 자격증
    2. 자격증 설명
    3. 공부 방법
    4. 추천 교재 및 강의
    5. 응시 사이트
    6. 응시 일정
    7. 취업 분야

    반드시 한국어로 답변하세요.
    """

    print("\nLLM 응답 생성 중...\n")

    try:

        response = llm.invoke(prompt)

        print("=" * 50)
        print("AI 답변")
        print("=" * 50)

        print("\n")
        print(response.content)

    except Exception as e:
        print(f"\nLLM 오류 발생: {e}")


# ==========================================
# 시작
# ==========================================

if __name__ == "__main__":
    main()


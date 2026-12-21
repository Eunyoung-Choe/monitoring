import os
import torch
import chromadb
import streamlit as st
from transformers import AutoTokenizer, AutoModel
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 0) 페이지 및 기본 설정
# =========================
st.set_page_config(
    page_title="한양여자대학교 모니터링단 AI 검색",
    page_icon="🔍",
    layout="centered",
)

load_dotenv()

EMBED_MODEL_NAME = "jhgan/ko-sroberta-multitask"  # 임베딩 모델
PERSIST_DIR      = "./mychroma"                   # 레포지토리 내 mychroma 폴더 경로
COLLECTION_NAME  = "MonitoringDocuments"          # 기존 컬렉션 이름
TOP_K            = 3                              # 검색 시 가져올 유사 문서 개수
LLM_MODEL        = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "한양여자대학교 전문대학혁신지원사업 학생 모니터링단 활동보고서에 대한 내용입니다. "
    "질문과 관련되어 제공된 아래 내용을 참고해서 답변해 주세요."
    # "If unsure, say '모르겠습니다'. 간결하게 요약을 먼저 말해주고, 조건이 있다면 조건별로 설명해 주세요."
)


def get_secret(key: str, default: str = None) -> str:
    """Streamlit Cloud Secrets 우선, 없으면 로컬 환경변수(.env)에서 로드"""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


# =========================
# 1) HuggingFace 임베딩 모델 로드 (캐싱)
# =========================
@st.cache_resource(show_spinner="임베딩 모델을 불러오는 중입니다...")
def load_embed_model():
    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL_NAME)
    embed_model = AutoModel.from_pretrained(EMBED_MODEL_NAME)
    embed_model.eval()
    return tokenizer, embed_model


tokenizer, embed_model = load_embed_model()


def embed_text(text: str) -> list[float]:
    """텍스트 1개 -> 임베딩 벡터 (기존 방식 그대로: last_hidden_state mean pooling)"""
    with torch.no_grad():
        tokens = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512,
        )
        outputs = embed_model(**tokens)
        vec = outputs.last_hidden_state.mean(dim=1).squeeze()
    return vec.tolist()  # chromadb는 list[float]를 받음


# =========================
# 2) 기존 ChromaDB 컬렉션 로드 (캐싱)
# =========================
@st.cache_resource(show_spinner="모니터링단 보고서 데이터베이스를 불러오는 중입니다...")
def load_collection():
    chroma_client = chromadb.PersistentClient(path=PERSIST_DIR)
    return chroma_client.get_collection(name=COLLECTION_NAME)


collection = load_collection()


# =========================
# 3) Retriever 함수
# =========================
def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    result = collection.query(
        query_embeddings=[embed_text(question)],  # 직접 임베딩해서 전달
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    docs = []
    for doc_id, text, meta, dist in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        docs.append({"id": doc_id, "content": text, "metadata": meta, "distance": dist})
    return docs


# =========================
# 4) LLM 클라이언트 (OpenAI 호환 게이트웨이)
# =========================
@st.cache_resource
def load_client():
    api_key = get_secret("OPENAI_API_KEY")
    base_url = get_secret("BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    return OpenAI(api_key=api_key, base_url=base_url)


client = load_client()


# =========================
# 5) RAG 실행 함수
# =========================
def rag_chain(question: str) -> tuple[str, list[dict]]:
    # (1) 유사 문서 검색
    docs = retrieve(question)
    context = "\n".join(d["content"] for d in docs)

    # (2) 프롬프트 구성 : system(지침) + user(질문/컨텍스트)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Question: {question}\nContext:\n{context}\nAnswer:"},
    ]

    # (3) LLM 호출
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=messages,
        temperature=0,
    )

    answer = response.choices[0].message.content
    return answer, docs


# =========================
# 6) Web UI (밝은 개나리색 테마)
# =========================
st.markdown(
    """
    <style>
        @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard/dist/web/static/pretendard.css');

        /* 밝은 개나리색 컬러 팔레트 */
        :root {
            --hy-forsythia: #FFE429;
            --hy-forsythia-bright: #FFF46B;
            --hy-forsythia-deep: #FFD700;
            --hy-cream: #FFFDF2;
            --hy-cream-soft: #FFF9DC;
            --hy-border: #F5DA4B;
            --hy-border-strong: #EBC700;
            --hy-text: #2B2200;
            --hy-text-muted: #5A4908;
        }

        /* 전체 앱 배경 및 기본 폰트 */
        .stApp,
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(180deg, #FFFDF2 0%, #FFF9DC 100%) !important;
            color: var(--hy-text) !important;
            font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif !important;
        }

        /* 상단 기본 헤더 및 하단 입력 영역 배경 정리 */
        [data-testid="stHeader"] {
            background: rgba(255, 253, 242, 0.85) !important;
            backdrop-filter: blur(8px);
        }
        [data-testid="stHeader"] button,
        [data-testid="stSidebarCollapseButton"] {
            color: var(--hy-text-muted) !important;
        }
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] {
            background: linear-gradient(180deg, rgba(255, 249, 220, 0) 0%, #FFF9DC 28%, #FFF9DC 100%) !important;
        }

        /* 본문 여백 */
        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 5rem;
        }

        /* 상단 헤더 배너 (화사한 개나리 그라데이션) */
        .hy-header {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #FFF46B 0%, #FFE429 55%, #FFD700 100%);
            color: var(--hy-text);
            padding: 1.7rem 1.9rem;
            border-radius: 20px;
            margin-bottom: 1.4rem;
            border: 1.5px solid rgba(255, 255, 255, 0.85);
            box-shadow: 0 10px 26px rgba(240, 198, 0, 0.24);
        }
        .hy-header::after {
            content: "";
            position: absolute;
            top: -45px;
            right: -35px;
            width: 170px;
            height: 170px;
            background: radial-gradient(circle, rgba(255, 255, 255, 0.5) 0%, rgba(255, 255, 255, 0) 70%);
            pointer-events: none;
        }
        .hy-header h2 {
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.48rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
            color: var(--hy-text) !important;
        }
        .hy-header p {
            margin: 0.5rem 0 0 0 !important;
            padding: 0 !important;
            font-size: 0.93rem !important;
            font-weight: 500;
            line-height: 1.5;
            color: #4D3E00 !important;
        }
        .hy-header [data-testid="stHeaderActionElements"] {
            display: none !important;
        }

        /* 사이드바 스타일 */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFBE2 0%, #FFF3AD 100%) !important;
            border-right: 1px solid #F2DC6E !important;
        }
        [data-testid="stSidebar"] h3 {
            color: #3B2F00 !important;
            font-size: 1.02rem !important;
            font-weight: 700 !important;
            padding-top: 0.2rem !important;
            margin-bottom: 0.45rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: var(--hy-text-muted) !important;
            font-size: 0.87rem !important;
            line-height: 1.65 !important;
        }
        [data-testid="stSidebar"] hr {
            border-color: #ECD355 !important;
            margin: 1rem 0 !important;
        }

        /* 인라인 코드 배지 */
        code {
            background-color: #FFF2A6 !important;
            color: #524100 !important;
            border: 1px solid #F0D654 !important;
            border-radius: 6px !important;
            padding: 0.1rem 0.4rem !important;
            font-size: 0.84em !important;
        }

        /* 사이드바 및 공통 버튼 스타일 */
        div.stButton > button {
            border: 1.5px solid #F4D842 !important;
            color: #3B2F00 !important;
            background-color: #FFFFFF !important;
            border-radius: 12px !important;
            width: 100% !important;
            padding: 0.68rem 0.9rem !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            box-shadow: 0 2px 8px rgba(209, 173, 0, 0.09) !important;
            transition: all 0.2s ease !important;
        }
        div.stButton > button p {
            color: #3B2F00 !important;
            font-size: 0.87rem !important;
            font-weight: 500 !important;
            line-height: 1.45 !important;
            text-align: left !important;
            margin: 0 !important;
        }
        div.stButton > button:hover {
            background-color: #FFE73A !important;
            border-color: var(--hy-border-strong) !important;
            color: var(--hy-text) !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 14px rgba(235, 196, 0, 0.26) !important;
        }
        div.stButton > button:hover p {
            color: var(--hy-text) !important;
        }
        div.stButton > button:focus,
        div.stButton > button:active {
            border-color: var(--hy-border-strong) !important;
            box-shadow: 0 0 0 3px rgba(255, 224, 41, 0.35) !important;
            outline: none !important;
        }

        /* 채팅 메시지 카드 */
        [data-testid="stChatMessage"] {
            background-color: #FFFFFF !important;
            border: 1px solid #F6E48A !important;
            border-left: 4px solid #FFE12B !important;
            border-radius: 16px !important;
            padding: 1rem 1.15rem !important;
            margin-bottom: 0.85rem !important;
            box-shadow: 0 4px 14px rgba(176, 144, 0, 0.07) !important;
        }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"],
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li,
        [data-testid="stChatMessage"] span {
            color: var(--hy-text) !important;
            line-height: 1.65 !important;
        }
        [data-testid="stChatMessageAvatarCustom"] {
            background-color: #FFF29C !important;
            border: 1.5px solid #F3D53B !important;
            border-radius: 50% !important;
            box-shadow: 0 2px 6px rgba(219, 182, 0, 0.16);
        }

        /* 참고 문서 Expander */
        [data-testid="stExpander"] {
            background-color: #FFFBEA !important;
            border: 1px solid #F3DF75 !important;
            border-radius: 12px !important;
            overflow: hidden;
            margin-top: 0.65rem;
        }
        [data-testid="stExpander"] summary {
            background-color: #FFF7CC !important;
            color: #4A3B00 !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            padding: 0.6rem 0.9rem !important;
        }
        [data-testid="stExpander"] summary:hover {
            background-color: #FFEE8F !important;
            color: var(--hy-text) !important;
        }
        [data-testid="stExpander"] [data-testid="stCaptionContainer"],
        [data-testid="stExpander"] [data-testid="stCaptionContainer"] p {
            color: #574708 !important;
            line-height: 1.6 !important;
        }

        /* 하단 채팅 입력창 */
        [data-testid="stChatInput"] {
            background-color: #FFFFFF !important;
            border: 2px solid #F5D942 !important;
            border-radius: 18px !important;
            box-shadow: 0 4px 18px rgba(235, 196, 0, 0.16) !important;
            transition: all 0.2s ease !important;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: #F0C200 !important;
            box-shadow: 0 0 0 4px rgba(255, 228, 41, 0.30) !important;
        }
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background-color: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }
        [data-testid="stChatInput"] textarea {
            color: var(--hy-text) !important;
            caret-color: var(--hy-text) !important;
            background-color: transparent !important;
        }
        [data-testid="stChatInput"] textarea::placeholder {
            color: #917E36 !important;
        }
        [data-testid="stChatInput"] button {
            background-color: #FFE429 !important;
            color: var(--hy-text) !important;
            border-radius: 12px !important;
            transition: background-color 0.2s ease !important;
        }
        [data-testid="stChatInput"] button:hover {
            background-color: #FFD400 !important;
        }

        /* 스피너 텍스트 */
        [data-testid="stSpinner"] p {
            color: var(--hy-text-muted) !important;
        }

        /* 스크롤바 포인트 */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }
        ::-webkit-scrollbar-track {
            background: #FFF9DC;
        }
        ::-webkit-scrollbar-thumb {
            background: #F2D74A;
            border-radius: 8px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #E5C100;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# 헤더 영역
st.markdown(
    """
    <div class="hy-header">
        <h2>🔍 한양여자대학교 모니터링단 AI 도우미</h2>
        <p>모니터링단 6~9월 활동보고서에 대해 질문하면 관련 내용을 찾아 답변해 드립니다.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 사이드바: 안내 및 예시 질문
with st.sidebar:
    st.markdown("### 📌 서비스 안내")
    st.caption(f"• 모델: `{LLM_MODEL}`\n• 등록된 보고서 문서: `{collection.count()}건`")
    st.divider()

    st.markdown("### 💡 자주 묻는 질문")
    example_questions = [
        "6월 심리검사 모니터링에서 개선이 필요한 부분은 무엇인가요?",
        "7월 AI 협업 PPT & 보고서 실습의 좋았던 점을 알려주세요.",
        "8월 총장님과 함께하는 타운홀 미팅은 언제, 어디서 진행되었나요?",
        "9월 텀블러 스탬프 챌린지에 대한 개선 의견은 무엇인가요?",
    ]
    selected_example = None
    for i, q in enumerate(example_questions):
        if st.button(q, key=f"ex_{i}"):
            selected_example = q

    st.divider()
    if st.button("🗑️ 대화 기록 초기화"):
        st.session_state.messages = []
        st.rerun()

# 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "안녕하세요! 한양여자대학교 모니터링단 AI 도우미입니다. 6~9월 모니터링 활동 프로그램 내용, 좋았던 점, 개선 의견 등 궁금한 내용을 물어보세요.",
            "docs": [],
        }
    ]

# 기존 대화 출력
for msg in st.session_state.messages:
    avatar = "🔍" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg.get("docs"):
            with st.expander("📚 참고한 보고서 내용 보기"):
                for i, d in enumerate(msg["docs"], 1):
                    st.markdown(f"**[참고 {i}]** (유사도 거리: `{d['distance']:.4f}`)")
                    st.caption(d["content"])

# 사용자 입력 처리 (채팅창 입력 또는 사이드바 예시 버튼 클릭)
user_input = st.chat_input("모니터링단 활동보고서에 대해 궁금한 내용을 입력하세요...")
prompt = selected_example or user_input

if prompt:
    # 사용자 메시지 표시 및 저장
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="👤"):
        st.markdown(prompt)

    # AI 답변 생성
    with st.chat_message("assistant", avatar="🔍"):
        with st.spinner("활동보고서를 검색하고 답변을 생성하는 중입니다..."):
            try:
                answer, docs = rag_chain(prompt)
                st.markdown(answer)
                if docs:
                    with st.expander("📚 참고한 보고서 내용 보기"):
                        for i, d in enumerate(docs, 1):
                            st.markdown(f"**[참고 {i}]** (유사도 거리: `{d['distance']:.4f}`)")
                            st.caption(d["content"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "docs": docs}
                )
            except Exception as e:
                error_msg = f"답변 생성 중 오류가 발생했습니다: `{e}`"
                st.error(error_msg)

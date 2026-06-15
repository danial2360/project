# ============================================================
#  سامانه RAG پایگاه دانش پوشاک
#  سایت‌ها: chibepoosham.com | luxtehran.com | zibamoon.com
#  اجرا در VSCode — python rag_fashion.py
# ============================================================

# ── Import ───────────────────────────────────────────────────
import requests
from bs4 import BeautifulSoup
import time, re, hashlib
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings("ignore")

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

import pandas as pd
from tabulate import tabulate

# ── تنظیمات ─────────────────────────────────────────────────
TOPIC = "پوشاک"

TARGET_WEBSITES = [
    {
        "name": "چی‌بپوشم",
        "url": "https://chibepoosham.com/",
        "max_pages": 15,
        "category": "پوشاک / مد و استایل",
    },
    {
        "name": "لاکس تهران",
        "url": "https://luxtehran.com/",
        "max_pages": 15,
        "category": "پوشاک / مد لاکچری",
    },
    {
        "name": "زیبامون",
        "url": "https://www.zibamoon.com/",
        "max_pages": 15,
        "category": "پوشاک / مد و زیبایی",
    },
]

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_MODEL    = "llama3.2"          # ollama pull llama3.2
CHROMA_DIR      = "./chroma_fashion"
TOP_K           = 10


# ════════════════════════════════════════════════════════════
#  بخش 1 — Web Crawler
# ════════════════════════════════════════════════════════════
class WebCrawler:
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "fa,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }

    def __init__(self, delay: float = 1.5):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

    def fetch(self, url: str) -> Optional[BeautifulSoup]:
        try:
            r = self.session.get(url, timeout=15)
            r.raise_for_status()
            r.encoding = r.apparent_encoding or "utf-8"
            return BeautifulSoup(r.text, "lxml")
        except Exception as e:
            print(f"  ⚠  خطا {url[:60]}: {e}")
            return None

    def extract_text(self, soup: BeautifulSoup) -> str:
        for tag in soup(["script","style","nav","footer","header","aside","iframe","form"]):
            tag.decompose()
        parts = []
        for tag in soup.find_all(["p","h1","h2","h3","h4","li","td","article","section"]):
            t = tag.get_text(separator=" ", strip=True)
            if len(t) > 40:
                parts.append(t)
        return "\n".join(parts)

    def extract_title(self, soup: BeautifulSoup) -> str:
        t = soup.find("title")
        if t: return t.get_text(strip=True)
        h = soup.find("h1")
        return h.get_text(strip=True) if h else "بدون عنوان"

    def get_links(self, soup: BeautifulSoup, base: str) -> List[str]:
        domain = urlparse(base).netloc
        links = set()
        for a in soup.find_all("a", href=True):
            full = urljoin(base, a["href"]).split("#")[0]
            if urlparse(full).netloc == domain and full.startswith("http"):
                links.add(full)
        return list(links)

    def crawl(self, site: Dict) -> List[Dict]:
        url, name = site["url"], site["name"]
        max_p     = site.get("max_pages", 15)
        cat       = site.get("category", "عمومی")

        print(f"\n🌐 خزش: {name}  ({url})")
        to_visit, visited, docs = [url], set(), []

        while to_visit and len(visited) < max_p:
            cur = to_visit.pop(0)
            if cur in visited: continue
            visited.add(cur)

            print(f"  [{len(visited):02d}/{max_p}] {cur[:80]}")
            soup = self.fetch(cur)
            if not soup: continue

            text = self.extract_text(soup)
            if len(text) < 200: continue

            docs.append({
                "url": cur, "title": self.extract_title(soup),
                "text": text, "source": name, "category": cat,
            })
            for lnk in self.get_links(soup, url):
                if lnk not in visited:
                    to_visit.append(lnk)
            time.sleep(self.delay)

        print(f"  ✅ {len(docs)} صفحه از {name}")
        return docs


# ════════════════════════════════════════════════════════════
#  بخش 2 — موتور جستجوی معنایی با Net Score
# ════════════════════════════════════════════════════════════
class SemanticSearchEngine:
    def __init__(self, vs: Chroma, top_k: int = 10):
        self.vs, self.top_k = vs, top_k

    def net_score(self, sim: float, text: str, query: str) -> float:
        sim = min(max(sim, 0.0), 1.0)

        L = len(text)
        ls = 0.3 if L < 100 else (0.7 if L < 300 else (1.0 if L < 800 else 0.8))

        qw = set(re.findall(r'\w+', query.lower()))
        tw = set(re.findall(r'\w+', text.lower()))
        ks = len(qw & tw) / len(qw) if qw else 0.0

        return round(0.60*sim + 0.15*ls + 0.25*ks, 4)

    def search(self, query: str) -> pd.DataFrame:
        results = self.vs.similarity_search_with_relevance_scores(query, k=self.top_k)
        rows = []
        for doc, sim in results:
            ns = self.net_score(sim, doc.page_content, query)
            rows.append({
                "رتبه":      0,
                "عنوان":     doc.metadata.get("title","")[:55],
                "منبع":      doc.metadata.get("source",""),
                "دسته‌بندی": doc.metadata.get("category",""),
                "بخش متن":  doc.page_content[:180].replace("\n"," ") + " ...",
                "sim_score": round(sim, 4),
                "net_score": ns,
                "لینک":     doc.metadata.get("url",""),
            })
        df = (pd.DataFrame(rows)
                .sort_values("net_score", ascending=False)
                .reset_index(drop=True))
        df["رتبه"] = df.index + 1
        return df

    def display(self, query: str) -> pd.DataFrame:
        print(f"\n{'═'*72}")
        print(f"🔍  جستجو: «{query}»")
        print(f"{'═'*72}")

        df = self.search(query)
        if df.empty:
            print("❌ نتیجه‌ای یافت نشد"); return df

        show = df[["رتبه","عنوان","منبع","دسته‌بندی","بخش متن","sim_score","net_score","لینک"]]
        print(tabulate(show, headers="keys", tablefmt="fancy_grid",
                       showindex=False, maxcolwidths=[4,20,12,18,40,10,10,35]))

        print(f"\n🏆 بهترین: '{df.iloc[0]['عنوان']}'  |  Net Score: {df.iloc[0]['net_score']}")
        return df


# ════════════════════════════════════════════════════════════
#  بخش 3 — RAG با Ollama
# ════════════════════════════════════════════════════════════
PERSIAN_PROMPT = PromptTemplate(
    template="""
شما یک دستیار هوشمند متخصص پوشاک و مد هستید.
بر اساس اطلاعات زیر به سؤال کاربر پاسخ دهید:

{context}

سؤال: {question}

پاسخ جامع و دقیق به فارسی:""",
    input_variables=["context","question"],
)

def build_rag_chain(vs: Chroma):
    try:
        llm = Ollama(model=OLLAMA_MODEL, base_url="http://localhost:11434", temperature=0.3)
        retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 5})
        chain = RetrievalQA.from_chain_type(
            llm=llm, chain_type="stuff", retriever=retriever,
            chain_type_kwargs={"prompt": PERSIAN_PROMPT},
            return_source_documents=True,
        )
        print(f"✅ Ollama متصل شد  |  مدل: {OLLAMA_MODEL}")
        return chain
    except Exception as e:
        print(f"⚠  Ollama در دسترس نیست: {e}")
        print(f"   دستور نصب: ollama pull {OLLAMA_MODEL}  و سپس: ollama serve")
        return None


def ask(query: str, search_engine: SemanticSearchEngine, rag_chain=None):
    df = search_engine.display(query)

    if rag_chain:
        print("\n🤖 در حال تولید پاسخ با LLM ...")
        try:
            res = rag_chain({"query": query})
            print(f"\n{'─'*72}\n📝 پاسخ هوش مصنوعی:\n{'─'*72}")
            print(res["result"])
            srcs = {d.metadata.get("url") for d in res.get("source_documents",[])}
            if srcs:
                print("\n📚 منابع:")
                for s in srcs: print(f"  🔗 {s}")
        except Exception as e:
            print(f"❌ خطا در LLM: {e}")
    else:
        print("\n⚠  Ollama متصل نیست — فقط جستجوی معنایی نمایش داده شد.")
    return df


# ════════════════════════════════════════════════════════════
#  اجرای اصلی
# ════════════════════════════════════════════════════════════
if __name__ == "__main__":

    # ── گام 1: Crawl ─────────────────────────────────────────
    print("\n" + "█"*72)
    print(f"  سامانه RAG پایگاه دانش — موضوع: {TOPIC}")
    print("█"*72)

    crawler  = WebCrawler(delay=1.5)
    raw_docs = []
    for site in TARGET_WEBSITES:
        raw_docs.extend(crawler.crawl(site))

    print(f"\n📊 جمع کل اسناد خزش‌شده: {len(raw_docs)}")

    # ── گام 2: Chunking ──────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
        separators=["\n\n","\n","."," ",""],
    )
    lc_docs: List[Document] = []
    for raw in raw_docs:
        for i, chunk in enumerate(splitter.split_text(raw["text"])):
            lc_docs.append(Document(
                page_content=chunk,
                metadata={
                    "source":   raw["source"],
                    "url":      raw["url"],
                    "title":    raw["title"],
                    "category": raw["category"],
                    "chunk_id": i,
                }
            ))
    print(f"✂  تعداد chunk: {len(lc_docs)}")

    # ── گام 3: Embedding + ChromaDB ──────────────────────────
    print(f"\n⏳ بارگذاری مدل Embedding …  (اولین بار چند دقیقه)")
    emb = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("✅ Embedding بارگذاری شد")

    print("⏳ ایندکس‌گذاری در ChromaDB …")
    vs = Chroma.from_documents(
        documents=lc_docs,
        embedding=emb,
        persist_directory=CHROMA_DIR,
        collection_name="fashion_kb",
    )
    print(f"✅ ChromaDB ذخیره شد  |  {vs._collection.count()} بردار  |  {CHROMA_DIR}")

    # ── گام 4: موتور جستجو ───────────────────────────────────
    engine = SemanticSearchEngine(vs, top_k=TOP_K)

    # ── گام 5: اتصال Ollama ──────────────────────────────────
    rag = build_rag_chain(vs)

    # ── گام 6: سؤالات آزمایشی ────────────────────────────────
    test_queries = [
        "ست لباس مجلسی زنانه",
        "بهترین رنگ‌های پوشاک پاییز ۱۴۰۳",
        "راهنمای انتخاب کت و شلوار مردانه",
    ]

    for q in test_queries:
        ask(q, engine, rag)
        print()

    # ── گام 7: حلقه تعاملی ───────────────────────────────────
    print("\n" + "═"*72)
    print("💬  حالت تعاملی — برای خروج 'خروج' یا 'exit' بنویسید")
    print("═"*72)

    while True:
        try:
            q = input("\n❓ سؤال شما: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit","quit","خروج"}:
            print("👋 خداحافظ!")
            break
        ask(q, engine, rag)

# ============================================================
#  سامانه RAG پایگاه دانش پوشاک — نسخه ۲ (Flask + Query Expansion)
#  سایت‌ها: chibepoosham.com | luxtehran.com | zibamoon.com
#
#  اجرا:
#    حالت ساخت ایندکس (یک‌بار):   python rag_fashion.py --crawl
#    اجرای وب‌اپ (بعد از ایندکس): python rag_fashion.py --web
#    حالت ترمینال:                python rag_fashion.py
# ============================================================

# ── Import ───────────────────────────────────────────────────
import os, time, re, sys, json, argparse
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Optional
import warnings
warnings.filterwarnings("ignore")

import requests
from bs4 import BeautifulSoup
import pandas as pd
from tabulate import tabulate

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Embedding و Ollama — سازگار با چند نسخه (langchain 1 و قدیمی‌تر)
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except Exception:
    from langchain_community.embeddings import HuggingFaceEmbeddings

try:
    from langchain_ollama import OllamaLLM as Ollama
except Exception:
    from langchain_community.llms import Ollama

# ── تنظیمات ─────────────────────────────────────────────────
TOPIC = "پوشاک"

TARGET_WEBSITES = [
    {"name": "چی‌بپوشم", "url": "https://chibepoosham.com/",  "max_pages": 15, "category": "پوشاک / مد و استایل"},
    {"name": "لاکس تهران", "url": "https://luxtehran.com/",   "max_pages": 15, "category": "پوشاک / مد لاکچری"},
    {"name": "زیبامون",   "url": "https://www.zibamoon.com/", "max_pages": 15, "category": "پوشاک / مد و زیبایی"},
]

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_MODEL    = "llama3.2"          # ollama pull llama3.2
OLLAMA_URL      = "http://localhost:11434"
CHROMA_DIR      = "./chroma_fashion"
COLLECTION      = "fashion_kb"
TOP_K           = 10


# ════════════════════════════════════════════════════════════
#  بخش 1 — Web Crawler  (بدون تغییر منطقی نسبت به نسخه قبل)
# ════════════════════════════════════════════════════════════
class WebCrawler:
    HEADERS = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/120.0.0.0 Safari/537.36"),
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
        max_p = site.get("max_pages", 15)
        cat   = site.get("category", "عمومی")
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
            docs.append({"url": cur, "title": self.extract_title(soup),
                         "text": text, "source": name, "category": cat})
            for lnk in self.get_links(soup, url):
                if lnk not in visited:
                    to_visit.append(lnk)
            time.sleep(self.delay)
        print(f"  ✅ {len(docs)} صفحه از {name}")
        return docs


# ════════════════════════════════════════════════════════════
#  بخش 2 — Query Expansion  (نکته‌ی کلیدی استاد)
#  قبل از embedding، query کاربر را با LLM گسترش می‌دهیم تا
#  مترادف‌ها و اصطلاحات هم‌معنا اضافه شوند و recall بالا برود.
# ════════════════════════════════════════════════════════════
EXPANSION_PROMPT = PromptTemplate(
    template="""تو یک متخصص حوزه پوشاک و مد فارسی هستی.
وظیفه‌ات این است که عبارت جستجوی کاربر را برای موتور جستجوی معنایی غنی‌سازی کنی.
کلمات مترادف، اصطلاحات تخصصی و عبارات مرتبط هم‌معنا را اضافه کن.
فقط و فقط یک خط متن خروجی بده، بدون توضیح و بدون شماره‌گذاری.

عبارت کاربر: {query}

عبارت گسترش‌یافته:""",
    input_variables=["query"],
)

# فالبک آفلاین: اگر Ollama در دسترس نبود، با یک دیکشنری مترادف ساده
# عبارت را گسترش می‌دهیم تا سیستم هرگز کرش نکند.
SYNONYM_MAP = {
    "لباس":   ["پوشاک", "ست", "استایل"],
    "مهمونی": ["مجلسی", "میهمانی", "رسمی"],
    "مهمانی": ["مجلسی", "میهمانی", "رسمی"],
    "مردانه": ["آقایان", "مردان"],
    "زنانه":  ["بانوان", "خانم‌ها", "دخترانه"],
    "کفش":    ["پاپوش", "بوت", "کتانی"],
    "رنگ":    ["پالت", "ترکیب رنگ", "رنگ‌بندی"],
    "پاییز":  ["پاییزه", "فصل سرد"],
    "تابستان":["تابستانه", "فصل گرم"],
    "کت":     ["کت و شلوار", "کاپشن", "بلیزر"],
    "شیک":    ["لاکچری", "خاص", "ترند"],
}


class QueryExpander:
    """گسترش‌دهنده‌ی query با اولویت LLM و فالبک دیکشنری."""

    def __init__(self, model: str = OLLAMA_MODEL, base_url: str = OLLAMA_URL):
        self.llm = None
        try:
            self.llm = Ollama(model=model, base_url=base_url, temperature=0.2)
            # یک فراخوانی سبک برای اطمینان از در دسترس بودن سرور
            self.llm.invoke("سلام")
            print(f"✅ Query Expansion با LLM فعال شد  |  مدل: {model}")
        except Exception as e:
            print(f"⚠  LLM برای گسترش query در دسترس نیست → فالبک دیکشنری ({e})")
            self.llm = None

    def _fallback(self, query: str) -> str:
        extra = []
        for word, syns in SYNONYM_MAP.items():
            if word in query:
                extra.extend(syns)
        return (query + " " + " ".join(extra)).strip() if extra else query

    def expand(self, query: str) -> str:
        if self.llm is None:
            return self._fallback(query)
        try:
            prompt = EXPANSION_PROMPT.format(query=query)
            out = self.llm.invoke(prompt)
            # در نسخه‌های مختلف، خروجی ممکن است رشته یا آبجکت باشد
            out = (out if isinstance(out, str) else getattr(out, "content", str(out)))
            out = out.strip().replace("\n", " ")
            # خروجی LLM را با عبارت اصلی ترکیب می‌کنیم تا وزن کلمات اصلی حفظ شود
            return f"{query} {out}".strip() if out else query
        except Exception:
            return self._fallback(query)


# ════════════════════════════════════════════════════════════
#  بخش 3 — موتور جستجوی معنایی با Net Score + Query Expansion
# ════════════════════════════════════════════════════════════
class SemanticSearchEngine:
    def __init__(self, vs: Chroma, expander: QueryExpander, top_k: int = 10):
        self.vs, self.expander, self.top_k = vs, expander, top_k

    def net_score(self, sim: float, text: str, query: str) -> float:
        sim = min(max(sim, 0.0), 1.0)
        L = len(text)
        ls = 0.3 if L < 100 else (0.7 if L < 300 else (1.0 if L < 800 else 0.8))
        qw = set(re.findall(r'\w+', query.lower()))
        tw = set(re.findall(r'\w+', text.lower()))
        ks = len(qw & tw) / len(qw) if qw else 0.0
        return round(0.60*sim + 0.15*ls + 0.25*ks, 4)

    def search(self, query: str) -> (pd.DataFrame, str):
        # ── گام مهم: ابتدا گسترش query، سپس embedding ──
        expanded = self.expander.expand(query)
        results = self.vs.similarity_search_with_relevance_scores(expanded, k=self.top_k)
        rows = []
        for doc, sim in results:
            ns = self.net_score(sim, doc.page_content, expanded)
            rows.append({
                "رتبه": 0,
                "عنوان": doc.metadata.get("title","")[:55],
                "منبع":  doc.metadata.get("source",""),
                "دسته‌بندی": doc.metadata.get("category",""),
                "بخش متن": doc.page_content[:180].replace("\n"," ") + " ...",
                "sim_score": round(sim, 4),
                "net_score": ns,
                "لینک": doc.metadata.get("url",""),
            })
        if not rows:
            return pd.DataFrame(), expanded
        df = (pd.DataFrame(rows)
                .sort_values("net_score", ascending=False)
                .reset_index(drop=True))
        df["رتبه"] = df.index + 1
        return df, expanded

    def display(self, query: str) -> pd.DataFrame:
        print(f"\n{'═'*72}\n🔍  جستجو: «{query}»\n{'═'*72}")
        df, expanded = self.search(query)
        print(f"🧠 عبارت گسترش‌یافته: {expanded}")
        if df.empty:
            print("❌ نتیجه‌ای یافت نشد"); return df
        show = df[["رتبه","عنوان","منبع","دسته‌بندی","بخش متن","sim_score","net_score","لینک"]]
        print(tabulate(show, headers="keys", tablefmt="fancy_grid",
                       showindex=False, maxcolwidths=[4,20,12,18,40,10,10,35]))
        print(f"\n🏆 بهترین: '{df.iloc[0]['عنوان']}'  |  Net Score: {df.iloc[0]['net_score']}")
        return df


# ════════════════════════════════════════════════════════════
#  بخش 4 — RAG با Ollama
# ════════════════════════════════════════════════════════════
PERSIAN_PROMPT = PromptTemplate(
    template="""شما یک دستیار هوشمند متخصص پوشاک و مد هستید.
بر اساس اطلاعات زیر به سؤال کاربر پاسخ دهید:

{context}

سؤال: {question}

پاسخ جامع و دقیق به فارسی:""",
    input_variables=["context","question"],
)

def build_rag_chain(vs: Chroma):
    """ساخت زنجیره‌ی RAG با LCEL (سازگار با langchain 1)."""
    try:
        llm = Ollama(model=OLLAMA_MODEL, base_url=OLLAMA_URL, temperature=0.3)
        retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": 5})

        def format_docs(docs):
            return "\n\n".join(d.page_content for d in docs)

        # زنجیره با LCEL: بازیابی → ساخت context → پرامپت → LLM → متن
        rag = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | PERSIAN_PROMPT
            | llm
            | StrOutputParser()
        )

        # یک wrapper تا خروجی مثل قبل {"result":..., "source_documents":...} باشد
        class RagWrapper:
            def __init__(self, chain, retriever):
                self.chain, self.retriever = chain, retriever
            def __call__(self, inputs):
                q = inputs["query"]
                answer = self.chain.invoke(q)
                srcs = self.retriever.invoke(q)
                return {"result": answer, "source_documents": srcs}

        print(f"✅ Ollama (RAG) متصل شد  |  مدل: {OLLAMA_MODEL}")
        return RagWrapper(rag, retriever)
    except Exception as e:
        print(f"⚠  Ollama در دسترس نیست: {e}")
        return None


# ════════════════════════════════════════════════════════════
#  بخش 5 — بارگذاری / ساخت پایگاه برداری
# ════════════════════════════════════════════════════════════
def get_embeddings():
    print("⏳ بارگذاری مدل Embedding …")
    emb = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print("✅ Embedding بارگذاری شد")
    return emb

def build_index() -> Chroma:
    """خزش سایت‌ها، chunking، embedding و ذخیره در ChromaDB."""
    crawler = WebCrawler(delay=1.5)
    raw_docs = []
    for site in TARGET_WEBSITES:
        raw_docs.extend(crawler.crawl(site))
    print(f"\n📊 جمع کل اسناد: {len(raw_docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=100,
        separators=["\n\n","\n","."," ",""],
    )
    lc_docs: List[Document] = []
    for raw in raw_docs:
        for i, chunk in enumerate(splitter.split_text(raw["text"])):
            lc_docs.append(Document(page_content=chunk, metadata={
                "source": raw["source"], "url": raw["url"],
                "title": raw["title"], "category": raw["category"], "chunk_id": i,
            }))
    print(f"✂  تعداد chunk: {len(lc_docs)}")

    emb = get_embeddings()
    print("⏳ ایندکس‌گذاری در ChromaDB …")
    vs = Chroma.from_documents(documents=lc_docs, embedding=emb,
                               persist_directory=CHROMA_DIR, collection_name=COLLECTION)
    print(f"✅ ChromaDB ذخیره شد  |  {vs._collection.count()} بردار")
    return vs

def load_index() -> Chroma:
    """بارگذاری پایگاه برداری ذخیره‌شده (بدون خزش مجدد)."""
    emb = get_embeddings()
    vs = Chroma(persist_directory=CHROMA_DIR, collection_name=COLLECTION, embedding_function=emb)
    print(f"✅ ChromaDB بارگذاری شد  |  {vs._collection.count()} بردار")
    return vs


# ════════════════════════════════════════════════════════════
#  بخش 6 — رابط وب Flask
# ════════════════════════════════════════════════════════════
def run_web(engine: SemanticSearchEngine, rag_chain):
    from flask import Flask, request, jsonify, render_template_string
    app = Flask(__name__)

    @app.route("/")
    def home():
        return render_template_string(HTML_PAGE)

    @app.route("/api/search", methods=["POST"])
    def api_search():
        data = request.get_json(force=True)
        query = (data.get("query") or "").strip()
        if not query:
            return jsonify({"error": "عبارت خالی است"}), 400

        df, expanded = engine.search(query)
        results = df.to_dict(orient="records") if not df.empty else []

        answer, sources = None, []
        if rag_chain and data.get("use_llm", True):
            try:
                res = rag_chain({"query": query})
                answer = res["result"]
                sources = sorted({d.metadata.get("url") for d in res.get("source_documents", [])})
            except Exception as e:
                answer = f"خطا در تولید پاسخ: {e}"

        return jsonify({
            "query": query, "expanded": expanded,
            "results": results, "answer": answer, "sources": sources,
        })

    print("\n🚀 وب‌اپ روی http://localhost:5000 اجرا شد")
    app.run(host="0.0.0.0", port=5000, debug=False)


HTML_PAGE = """
<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>سامانه RAG پوشاک</title>
<style>
  :root { --bg:#0f1226; --card:#1a1f3a; --accent:#7c5cff; --accent2:#00d4aa;
          --text:#e8e9f3; --muted:#9aa0c0; --border:#2a3157; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:Tahoma,'Segoe UI',sans-serif; background:var(--bg);
         color:var(--text); padding:24px; line-height:1.7; }
  .wrap { max-width:1100px; margin:0 auto; }
  h1 { font-size:26px; margin-bottom:4px; }
  .sub { color:var(--muted); margin-bottom:24px; font-size:14px; }
  .searchbar { display:flex; gap:10px; margin-bottom:20px; }
  input[type=text] { flex:1; padding:14px 16px; border-radius:12px; border:1px solid var(--border);
         background:var(--card); color:var(--text); font-size:16px; }
  button { padding:14px 26px; border:none; border-radius:12px; cursor:pointer;
         background:var(--accent); color:#fff; font-size:16px; font-weight:bold; }
  button:hover { opacity:.9; }
  .loader { display:none; color:var(--accent2); margin:12px 0; }
  .expanded { background:var(--card); border:1px dashed var(--accent); border-radius:10px;
         padding:12px 16px; margin-bottom:18px; font-size:14px; display:none; }
  .expanded b { color:var(--accent2); }
  .answer { background:linear-gradient(135deg,#1a1f3a,#231a47); border:1px solid var(--border);
         border-radius:14px; padding:20px; margin-bottom:24px; display:none; }
  .answer h3 { color:var(--accent2); margin-bottom:10px; }
  .sources a { color:var(--accent); display:block; font-size:13px; margin-top:4px; word-break:break-all; }
  table { width:100%; border-collapse:collapse; background:var(--card); border-radius:12px; overflow:hidden; }
  th, td { padding:10px 12px; text-align:right; border-bottom:1px solid var(--border); font-size:13px; }
  th { background:#222850; color:var(--accent2); }
  tr:hover td { background:#20264a; }
  .score { font-weight:bold; color:var(--accent2); }
  .src-tag { background:var(--accent); color:#fff; padding:2px 8px; border-radius:6px; font-size:11px; }
  a.link { color:var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <h1>🧥 سامانه RAG پایگاه دانش پوشاک</h1>
  <div class="sub">جستجوی معنایی + گسترش هوشمند عبارت (Query Expansion) + پاسخ مبتنی بر LLM</div>

  <div class="searchbar">
    <input type="text" id="q" placeholder="مثلاً: لباس مهمونی زنانه شیک ..."
           onkeydown="if(event.key==='Enter')doSearch()">
    <button onclick="doSearch()">جستجو</button>
  </div>

  <div class="loader" id="loader">⏳ در حال جستجو و تولید پاسخ ...</div>
  <div class="expanded" id="expanded"></div>
  <div class="answer" id="answer"></div>
  <div id="results"></div>
</div>

<script>
async function doSearch() {
  const q = document.getElementById('q').value.trim();
  if(!q) return;
  document.getElementById('loader').style.display='block';
  document.getElementById('expanded').style.display='none';
  document.getElementById('answer').style.display='none';
  document.getElementById('results').innerHTML='';

  try {
    const r = await fetch('/api/search', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({query:q, use_llm:true})
    });
    const d = await r.json();
    document.getElementById('loader').style.display='none';

    const exp = document.getElementById('expanded');
    exp.innerHTML = '🧠 <b>عبارت گسترش‌یافته:</b> ' + d.expanded;
    exp.style.display='block';

    if(d.answer){
      const a = document.getElementById('answer');
      let html = '<h3>📝 پاسخ هوش مصنوعی</h3><div>'+d.answer+'</div>';
      if(d.sources && d.sources.length){
        html += '<div class="sources" style="margin-top:12px"><b>📚 منابع:</b>';
        d.sources.forEach(s=> html += '<a href="'+s+'" target="_blank">🔗 '+s+'</a>');
        html += '</div>';
      }
      a.innerHTML = html; a.style.display='block';
    }

    if(d.results && d.results.length){
      let t = '<table><tr><th>رتبه</th><th>عنوان</th><th>منبع</th><th>بخش متن</th><th>sim</th><th>net</th><th>لینک</th></tr>';
      d.results.forEach(row=>{
        t += '<tr><td>'+row['رتبه']+'</td><td>'+row['عنوان']+'</td>'+
             '<td><span class="src-tag">'+row['منبع']+'</span></td>'+
             '<td>'+row['بخش متن']+'</td>'+
             '<td>'+row['sim_score']+'</td>'+
             '<td class="score">'+row['net_score']+'</td>'+
             '<td><a class="link" href="'+row['لینک']+'" target="_blank">باز کردن</a></td></tr>';
      });
      t += '</table>';
      document.getElementById('results').innerHTML = t;
    } else {
      document.getElementById('results').innerHTML = '<p style="color:#9aa0c0">نتیجه‌ای یافت نشد.</p>';
    }
  } catch(e){
    document.getElementById('loader').style.display='none';
    document.getElementById('results').innerHTML = '<p style="color:#ff6b6b">خطا: '+e+'</p>';
  }
}
</script>
</body>
</html>
"""


# ════════════════════════════════════════════════════════════
#  بخش 7 — حلقه‌ی ترمینال
# ════════════════════════════════════════════════════════════
def run_terminal(engine: SemanticSearchEngine, rag_chain):
    test_queries = [
        "ست لباس مجلسی زنانه",
        "بهترین رنگ‌های پوشاک پاییز ۱۴۰۳",
        "راهنمای انتخاب کت و شلوار مردانه",
    ]
    for q in test_queries:
        engine.display(q)
        if rag_chain:
            try:
                res = rag_chain({"query": q})
                print(f"\n📝 پاسخ AI:\n{res['result']}\n")
            except Exception as e:
                print(f"❌ خطا در LLM: {e}")
        print()

    print("\n" + "═"*72)
    print("💬 حالت تعاملی — برای خروج 'خروج' یا 'exit'")
    print("═"*72)
    while True:
        try:
            q = input("\n❓ سؤال شما: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit","quit","خروج"}:
            print("👋 خداحافظ!"); break
        engine.display(q)
        if rag_chain:
            try:
                res = rag_chain({"query": q})
                print(f"\n📝 پاسخ AI:\n{res['result']}")
            except Exception as e:
                print(f"❌ خطا در LLM: {e}")


# ════════════════════════════════════════════════════════════
#  اجرای اصلی
# ════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="سامانه RAG پوشاک")
    parser.add_argument("--crawl", action="store_true", help="خزش سایت‌ها و ساخت ایندکس")
    parser.add_argument("--web",   action="store_true", help="اجرای رابط وب Flask")
    args = parser.parse_args()

    print("\n" + "█"*72)
    print(f"  سامانه RAG پایگاه دانش — موضوع: {TOPIC}")
    print("█"*72)

    # ── ساخت یا بارگذاری ایندکس ──
    if args.crawl or not os.path.exists(CHROMA_DIR):
        vs = build_index()
    else:
        print("ℹ  ایندکس موجود بارگذاری می‌شود (برای خزش مجدد: --crawl)")
        vs = load_index()

    # ── راه‌اندازی اجزا ──
    expander = QueryExpander()
    engine   = SemanticSearchEngine(vs, expander, top_k=TOP_K)
    rag      = build_rag_chain(vs)

    # ── انتخاب حالت اجرا ──
    if args.web:
        run_web(engine, rag)
    else:
        run_terminal(engine, rag)


if __name__ == "__main__":
    main()

"""Prototipe Tugas 3: pencarian BM25, Semantic Search, dan Hybrid RRF.
Jalankan: streamlit run app.py dari root repository.
Model akan diunduh saat dijalankan untuk pertama kali. Aplikasi memerlukan internet pertama kali.
"""
from pathlib import Path
from collections import Counter,defaultdict
import sys,math,hashlib,re,html,unicodedata
from io import StringIO
import numpy as np
import pandas as pd
import streamlit as st

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
# Prapemrosesan disalin dari implementasi kelompok pada Tugas 2, bukan memakai stemming baru.
STOPWORDS = set(['yang', 'dan', 'di', 'ke', 'dari', 'pada', 'adalah', 'merupakan', 'untuk', 'dengan', 'dalam', 'kepada', 'sebagai', 'atau', 'serta', 'telah', 'oleh', 'bahwa', 'ini', 'itu', 'sebuah', 'seorang', 'satu', 'beberapa', 'tersebut', 'dapat', 'bisa', 'akan', 'telah', 'juga', 'ada', 'tidak', 'bukan', 'agar', 'karena', 'maka', 'namun', 'tetapi', 'jika', 'saat', 'ketika', 'saatnya', 'yaitu', 'yakni', 'dimana', 'dimana', 'antara', 'tentang', 'terhadap', 'secara', 'semua', 'hanya', 'lebih', 'paling', 'lalu', 'setelah', 'sebelum', 'sudah', 'sedang', 'masih', 'suatu', 'tiap', 'setiap', 'masing', 'selama', 'termasuk', 'hingga', 'hingga', 'melalui', 'bagi', 'bahkan', 'tanpa', 'serta', 'pun', 'nya', 'para', 'kami', 'kita', 'mereka', 'kamu', 'anda', 'saya', 'dia', 'ia', 'dirinya', 'cukup', 'telah', 'sedang', 'terus', 'baik', 'sangat', 'masih', 'lain', 'lainnya', 'apa', 'siapa', 'bagaimana', 'kapan', 'mengapa'])
ROOTS = {'serang','jaring','pelangi','berita','sejarah','selular','sering','sistem','siber','sandi','peretas','pengguna'}
PROTECTED = set(['phishing', 'ransomware', 'malware', 'spyware', 'adware', 'trojan', 'rootkit', 'botnet', 'ddos', 'dos', 'sql', 'xss', 'csrf', 'rsa', 'md5', 'aes', 'hmac', 'ssh', 'https', 'http', 'tls', 'ssl', 'firewall', 'bitlocker', 'kerberos', 'webauthn', 'captcha', 'honeypot', 'microsoft', 'java', 'python', 'cyber', 'siber', 'hashing', 'hash', 'wifi', 'spam', 'lockbit', 'petya'])
def stem_id(token):
    if token in PROTECTED or len(token)<6 or not token.isalpha():return token
    x=token
    for suffix in ('kannya','annya','kan','nya','lah','kah','pun','an'):
        if x.endswith(suffix) and len(x)-len(suffix)>=4:x=x[:-len(suffix)];break
    if x in ROOTS:return x
    for prefix in ('memper','peng','meng','peny','meny','ber','ter','per','pem','pen','men','mem','pe','ke','se','di','me'):
        if x.startswith(prefix) and len(x)-len(prefix)>=4:
            root=x[len(prefix):]
            if prefix in ('peny','meny'):root='s'+root
            elif prefix=='pem' and root[0] in 'aiueo':root='p'+root
            elif prefix=='pen' and root[0] in 'aiueo':root='t'+root
            elif prefix in ('peng','meng') and root[0] in 'aiueo':root='k'+root
            x=root;break
    return x

def process(text):
    text=html.unescape(str(text))
    text=unicodedata.normalize('NFKC',text).lower()
    text=re.sub(r'https?://\S+|www\.\S+', ' ',text)
    text=re.sub(r'[^a-z0-9]+',' ',text)
    return [stem_id(w) for w in text.split() if len(w)>1 and w not in STOPWORDS]
MODEL_NAME='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
CHUNK_WORDS=68;CHUNK_OVERLAP=12;MAX_CHUNKS=12
RRF_K=60;RRF_POOL=50

st.set_page_config(page_title='CyberSearch | Tugas 3',page_icon='🔎',layout='wide', initial_sidebar_state='expanded')

@st.cache_data(show_spinner=False)
def load_data():
    file=BASE/'dataset_crawling_ir.csv'
    df=pd.read_csv(file,dtype=str).fillna('')
    needed=['doc_id','title','url','content','crawl_date']
    if not set(needed).issubset(df.columns):raise ValueError('Kolom CSV tidak lengkap')
    for col in needed: df[col]=df[col].str.strip()
    if (df[needed]=='').any().any(): raise ValueError('Ada nilai wajib kosong pada dataset.')
    if not df.doc_id.is_unique or not df.url.is_unique or df.content.duplicated().any():
        raise ValueError('Dataset memiliki ID, URL, atau isi duplikat.')
    if len(df)<100:raise ValueError('Minimal 100 dokumen diperlukan')
    return df.reset_index(drop=True)

@st.cache_resource(show_spinner='Mengunduh/memuat model Sentence Transformers...')
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)

def chunk_document(title,content):
    tokens=str(content).split()
    starts=list(range(0,len(tokens),CHUNK_WORDS-CHUNK_OVERLAP)) or [0]
    if len(starts)>MAX_CHUNKS:
        take=np.unique(np.round(np.linspace(0,len(starts)-1,MAX_CHUNKS)).astype(int))
        starts=[starts[i] for i in take]
    short_title=' '.join(str(title).split()[:14])
    return [short_title+' — '+' '.join(tokens[i:i+CHUNK_WORDS]) for i in starts if tokens[i:i+CHUNK_WORDS]]

@st.cache_data(show_spinner='Menyiapkan inverted index BM25...')
def prepare_bm25(df_json):
    rows=pd.read_json(StringIO(df_json),orient='records')
    tokens=[process(r.title+' '+r.content) for r in rows.itertuples()]
    inv=defaultdict(dict)
    for i,terms in enumerate(tokens):
        for term,tf in Counter(terms).items(): inv[term][i]=tf
    lengths=np.array([len(t) for t in tokens],dtype=float)
    return dict(inv),lengths,float(lengths.mean())

@st.cache_data(show_spinner=False)
def chunk_corpus(df_json):
    rows=pd.read_json(StringIO(df_json),orient='records')
    chunks=[]; owners=[]
    for i,r in enumerate(rows.itertuples()):
        for c in chunk_document(r.title,r.content):chunks.append(c);owners.append(i)
    return chunks,np.asarray(owners,dtype=int)

@st.cache_data(show_spinner='Menghitung embedding untuk koleksi artikel...')
def get_embeddings(df_fingerprint, model_name, chunks):
    model=load_model()
    texts=list(chunks)
    # Salin perlindungan batas subword dari notebook yang sudah dijalankan.
    if hasattr(model,'tokenizer'):
        ids=model.tokenizer(texts,add_special_tokens=True,truncation=False,
                            return_attention_mask=False)['input_ids']
        texts=[model.tokenizer.decode(seq[:model.max_seq_length],skip_special_tokens=True)
               if len(seq)>model.max_seq_length else txt for txt,seq in zip(texts,ids)]
    return model.encode(texts,batch_size=32,show_progress_bar=False,
                        normalize_embeddings=True,convert_to_numpy=True).astype('float32')


def rank_bm25(query, inv, lens, avgdl, count, k=10, k1=1.2, b=0.75):
    values=np.zeros(count,dtype=float)
    for term in set(process(query)):
        postings=inv.get(term,{})
        if not postings:continue
        idf=math.log(1+(count-len(postings)+.5)/(len(postings)+.5))
        for i,tf in postings.items():
            K=k1*(1-b+b*lens[i]/avgdl)
            values[i]+=idf*(tf*(k1+1))/(tf+K)
    return [(int(i),float(values[i])) for i in np.argsort(-values,kind='stable') if values[i]>0][:k]


def rank_semantic(query,model,embeddings,owners,count,k):
    v=model.encode([query],normalize_embeddings=True,convert_to_numpy=True)[0]
    matches=embeddings@v
    best=np.full(count,-np.inf)
    np.maximum.at(best,owners,matches)
    return [(int(i),float(best[i])) for i in np.argsort(-best,kind='stable')[:k]]

def rank_hybrid(bm,sem,k):
    scores=defaultdict(float)
    for ranking in (bm,sem):
        for rank,(i,_) in enumerate(ranking,1):scores[i]+=1/(RRF_K+rank)
    return [(int(i),float(v)) for i,v in sorted(scores.items(),key=lambda t:(-t[1],t[0]))[:k]]



from html import escape as html_escape
EVALUATION_QUERIES = [
    ("Q01", "autentikasi dua faktor", "D114;D40", "Autentikasi banyak faktor dan standar login modern"),
    ("Q02", "enkripsi kunci publik", "D97;D95;D99;D105;D91", "Kriptografi asimetris dan pengelolaan kunci"),
    ("Q03", "serangan ransomware", "D67;D136", "Ransomware dan kelompok terkait"),
    ("Q04", "phishing pengelabuan surel", "D17;D74", "Phishing dan penyaruan surel"),
    ("Q05", "serangan penolakan layanan", "D35;D33;D54;D147", "Serangan penolakan layanan (DoS/DDoS)"),
    ("Q06", "perlindungan kebocoran data pribadi", "D19;D42;D47;D11;D44", "Perlindungan data sensitif"),
    ("Q07", "keamanan jaringan firewall", "D12;D51;D57;D25", "Firewall dan keamanan jaringan"),
    ("Q08", "malware virus trojan", "D68;D141;D140;D133;D138;D139", "Virus, trojan, dan malware"),
    ("Q09", "hash kriptografi kata sandi", "D86;D101;D111;D94;D96", "Hash dan pengamanan kredensial"),
    ("Q10", "audit keamanan komputer", "D4;D48;D45", "Audit dan evaluasi keamanan"),
]


def fingerprint_json(df):
    raw=df.to_json(orient='records',force_ascii=False)
    return raw,hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]


def prepare_retrieval(df):
    """Model dan indeks baru dimuat pada halaman yang membutuhkannya."""
    raw,finger=fingerprint_json(df)
    inv,lens,avgdl=prepare_bm25(raw)
    chunks,owners=chunk_corpus(raw)
    model=load_model()
    emb=get_embeddings(finger,MODEL_NAME,chunks)
    if emb.shape!=(len(chunks),384):
        raise ValueError('Jumlah embedding tidak cocok dengan koleksi chunk.')
    return (inv,lens,avgdl,chunks,owners,model,emb)


def all_rankings(query,df,system,pool=50):
    inv,lens,avgdl,chunks,owners,model,emb=system
    n=len(df)
    bm=rank_bm25(query,inv,lens,avgdl,n,max(pool,RRF_POOL))
    sem=rank_semantic(query,model,emb,owners,n,max(pool,RRF_POOL))
    hy=rank_hybrid(bm,sem,max(pool,RRF_POOL))
    return {'BM25':bm,'Semantic Search':sem,'Hybrid RRF':hy}


def score_metrics(ranked_doc_ids,truth,k=5):
    """Precision@k, Recall@k, MRR@k, dan AP@k. AP denominator min(R,k)."""
    truth=set(truth)
    top=list(ranked_doc_ids)[:k]
    is_relevant=[d in truth for d in top]
    precision=sum(is_relevant)/k if k>0 else 0.0
    recall=sum(is_relevant)/len(truth) if truth else 0.0
    mrr=0.0
    ap_sum=0.0
    cumulative=0
    for i,relevant in enumerate(is_relevant,1):
        if relevant:
            cumulative+=1
            if mrr==0.0: mrr=1/i
            ap_sum+=cumulative/i
    denom=min(len(truth),k)
    ap=ap_sum/denom if denom else 0.0
    return precision,recall,mrr,ap


def evaluate_queries(df,system):
    doc_ids=df['doc_id'].astype(str).tolist()
    records=[];details=[]
    for qid,query,relevant_str,rationale in EVALUATION_QUERIES:
        relevant=set(relevant_str.split(';')) & set(doc_ids)
        if not relevant or relevant != set(relevant_str.split(';')):
            raise ValueError('Ground truth tidak cocok dengan koleksi: '+qid)
        rankings=all_rankings(query,df,system,50)
        by_method={}
        for method,ranking in rankings.items():
            ids=[doc_ids[i] for i,s in ranking[:10]]
            p5,r5,_,_=score_metrics(ids,relevant,k=5)
            _,_,mrr10,map10=score_metrics(ids,relevant,k=10)
            rec={"query_id":qid,"query":query,"metode":method,
                 "Precision@5":p5,"Recall@5":r5,"MRR@10":mrr10,"MAP@10":map10}
            records.append(rec)
            by_method[method]=ids
        details.append({"query_id":qid,"query":query,"ground_truth":';'.join(sorted(relevant)),
                        "ranking":by_method,"catatan":rationale})
    per_query=pd.DataFrame(records)
    averages=per_query.groupby('metode',as_index=False)[['Precision@5','Recall@5','MRR@10','MAP@10']].mean()
    order=['BM25','Semantic Search','Hybrid RRF']
    averages['metode']=pd.Categorical(averages['metode'],categories=order,ordered=True)
    averages=averages.sort_values('metode').reset_index(drop=True)
    return per_query,averages,details



# ===============================================================
# CYBERSEARCH — research dashboard
# ===============================================================
from urllib.parse import urlparse
import time
import importlib.metadata

METHODS=['BM25','Semantic Search','Hybrid RRF']
METHOD_INFO={
    'BM25':('Pencocokan kata','Kecocokan istilah dan frekuensi kata.','lexical'),
    'Semantic Search':('Kemiripan konteks','Embedding Transformer dan cosine similarity.','semantic'),
    'Hybrid RRF':('Gabungan ranking','Menggabungkan peringkat BM25 dan Semantic.','hybrid'),
}
COLORS={'BM25':'#0f766e','Semantic Search':'#2563eb','Hybrid RRF':'#7c3aed'}
METRICS=['Precision@5','Recall@5','MRR@10','MAP@10']
NOTEBOOK_SUMMARY=pd.DataFrame([
    ['BM25',.4800,.6967,1.0000,.6498],
    ['Semantic Search',.3800,.5367,.9100,.5391],
    ['Hybrid RRF',.4400,.6233,.9167,.6069],
],columns=['metode']+METRICS)

st.markdown("""
<style>
:root {
 --background:#f3f6fa;--surface:#ffffff;--ink:#17273a;--muted:#64748b;
 --line:#e0e7ee;--teal:#087f75;--nav:#102b39;--navSoft:#1b4050;
}
.stApp,[data-testid="stAppViewContainer"] {background:var(--background)!important;color:var(--ink)!important;}
[data-testid="stHeader"] {background:var(--background)!important;}
[data-testid="stMain"] {background:var(--background)!important;}
.block-container {max-width:1510px;padding:3.7rem 2.55rem 2.7rem!important;}
[data-testid="stMainBlockContainer"] {max-width:1510px;}
[data-testid="stMain"] :is(h1,h2,h3,h4,p,label,li) {color:var(--ink);}
[data-testid="stMain"] [data-testid="stCaptionContainer"] p {color:var(--muted)!important;}
[data-testid="stSidebar"] {background:var(--nav)!important;border-right:none!important;}
[data-testid="stSidebarContent"] {background:var(--nav)!important;padding-top:1.05rem!important;}
[data-testid="stSidebar"] :is(p,label,span,h1,h2,h3,small) {color:#dce9ef;}
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] {gap:6px;}
[data-testid="stSidebar"] [data-testid="stRadio"] label {
 width:100%;box-sizing:border-box;border:1px solid transparent;padding:12px 13px!important;
 border-radius:8px!important;background:transparent!important;min-height:42px;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {background:#1b4050!important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
 background:#1c4b56!important;border-color:#2b636d!important;box-shadow:inset 3px 0 #5ee4cc;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) p {color:white!important;font-weight:680;}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {display:none;}
[data-testid="stSidebar"] [data-testid="stRadio"] label p {font-size:.95rem!important;}
[data-testid="stSidebar"] button {color:#dce9ef!important;}
[data-testid="stSidebar"] button svg {fill:currentColor!important;}
[data-testid="stSidebarCollapsedControl"] button {color:#123343!important;}
.brand {display:flex;align-items:center;gap:11px;margin:9px 0 27px;}
.brand-mark {width:40px;height:40px;border:1px solid #72e6d2;background:#c2f5e8;color:#125a52;
 display:grid;place-items:center;border-radius:12px;font-weight:900;font-size:21px;flex:none;}
.brand-name {font-size:21px;font-weight:790;letter-spacing:-.65px;color:#fff;line-height:1.18;}
.brand-sub {font-size:11px;color:#a4c4cf!important;margin-top:3px;}
.side-label {font-size:11px;text-transform:uppercase;letter-spacing:1.45px;color:#94b3c0!important;font-weight:720;margin:8px 0;}
.side-meta {border-top:1px solid #2b4653;padding-top:19px;margin-top:30px;font-size:12px;line-height:1.7;color:#a4c4cf;}
.side-meta b {display:block;color:#f2fafb;font-size:13px;margin-bottom:5px;}
.eyebrow {font-size:12px;font-weight:680;color:var(--teal);margin-bottom:6px;}
.pagehead {display:flex;align-items:center;justify-content:space-between;gap:15px;padding:1px 0 4px;}
.pagehead h1 {font-size:clamp(27px,3vw,38px)!important;line-height:1.12!important;letter-spacing:-1.15px;font-weight:780!important;margin:0 0 8px!important;padding:0!important;}
.pagehead p {font-size:14px;line-height:1.55;color:var(--muted)!important;margin:0!important;}
.context-chip {display:inline-flex;align-items:center;gap:7px;white-space:nowrap;font-size:12px;color:#28635d;
 background:#e5f4ef;border:1px solid #cbe8e0;border-radius:30px;padding:8px 11px;font-weight:650;}
.dot {width:7px;height:7px;border-radius:50%;display:inline-block;background:#159583;}
.stats {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;margin:12px 0 3px;}
.stat-card {background:#fff;border:1px solid var(--line);border-radius:12px;padding:17px 19px;
 display:flex;align-items:center;justify-content:space-between;gap:10px;min-height:90px;box-shadow:0 2px 4px #243b5510;}
.stat-value {font-size:clamp(20px,2.2vw,29px);font-weight:790;letter-spacing:-1px;overflow-wrap:anywhere;line-height:1.12;color:var(--ink);}
.stat-label {font-size:12px;color:var(--muted);margin-top:5px;}
.stat-icon {display:grid;place-items:center;flex:none;width:39px;height:39px;background:#e9f4f1;color:#0f766e;
 border-radius:10px;font-size:17px;font-weight:740;}
[data-testid="stForm"] {border:1px solid var(--line)!important;border-radius:12px!important;background:#fff!important;padding:19px 21px!important;box-shadow:0 2px 5px #203a5410;}
[data-testid="stMain"] [data-baseweb="input"],[data-testid="stMain"] [data-baseweb="select"] > div {
 background:#fff!important;border:1px solid #cbd8e1!important;color:var(--ink)!important;border-radius:8px!important;
 box-shadow:none!important;
}
[data-testid="stMain"] input {color:var(--ink)!important;background:#fff!important;caret-color:var(--teal)!important;}
[data-testid="stMain"] input::placeholder {color:#8494a3!important;}
[data-testid="stMain"] [data-baseweb="select"] * {color:var(--ink)!important;}
[data-testid="stMain"] [data-baseweb="input"]:focus-within,
[data-testid="stMain"] [data-baseweb="select"]:focus-within {border-color:var(--teal)!important;box-shadow:0 0 0 2px #b2e4db!important;}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"] {background:#fff!important;color:#17273a!important;}
[data-baseweb="popover"] [role="option"] {color:#17273a!important;background:#fff!important;}
[data-baseweb="popover"] [role="option"]:hover,[data-baseweb="popover"] [aria-selected="true"] {background:#dff3ed!important;}
[data-testid="stWidgetLabel"] p {font-weight:650!important;font-size:13px!important;}
[data-testid="stMain"] :is(button[kind="primary"],button[kind="primaryFormSubmit"]) {
 background:#087f75!important;color:white!important;border:1px solid #087f75!important;
 border-radius:8px!important;font-weight:680!important;min-height:40px;
}
[data-testid="stMain"] :is(button[kind="primary"],button[kind="primaryFormSubmit"]) :is(p,span) {color:white!important;}
[data-testid="stMain"] :is(button[kind="primary"],button[kind="primaryFormSubmit"]):hover {
 background:#07695f!important;border-color:#07695f!important;
}
[data-testid="stMain"] :is(button[kind="secondary"],button[kind="secondaryFormSubmit"]) {
 background:white!important;color:#29465b!important;border:1px solid #d5e1e9!important;border-radius:8px!important;
}
[data-testid="stMain"] :is(button[kind="secondary"],button[kind="secondaryFormSubmit"]) p {color:#29465b!important;}
[data-testid="stMain"] button[kind="secondary"]:hover {border-color:#0f766e!important;color:#0f766e!important;}
.section-title {font-size:18px;font-weight:750;letter-spacing:-.28px;color:var(--ink);margin:5px 0 3px;}
.section-desc {font-size:12.5px;color:var(--muted);line-height:1.55;margin-bottom:5px;}
.small-label {font-size:12px;font-weight:650;color:#526779;margin-bottom:2px;}
.method-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:13px;margin:4px 0 0;}
.method-card {background:#fff;border:1px solid var(--line);border-radius:12px;padding:16px 17px;min-height:112px;}
.method-name {font-size:13.5px;font-weight:750;margin:9px 0 5px;color:var(--ink);}
.method-desc {font-size:12px;color:var(--muted);line-height:1.5;}
.method-tag {display:inline-flex;align-items:center;font-size:10.5px;font-weight:680;padding:4px 8px;border-radius:5px;background:#e8f6f1;color:#0f766e;}
.method-tag.semantic {background:#eaf0ff;color:#315bbf;}
.method-tag.hybrid {background:#f1eaff;color:#7042ba;}
.empty-state {background:#fff;border:1px dashed #cbd8e1;border-radius:12px;padding:23px 24px;}
.empty-state b {display:block;font-size:17px;margin-bottom:6px;color:var(--ink);}
.empty-state div {font-size:13px;color:var(--muted);line-height:1.6;}
.results-head {display:flex;align-items:center;justify-content:space-between;gap:14px;margin-top:5px;}
.results-head h2 {font-size:21px!important;margin:0!important;padding:0!important;font-weight:760!important;}
.results-head .note {font-size:12px;color:var(--muted);line-height:1.5;}
.result-card {display:grid;grid-template-columns:34px minmax(0,1fr) auto;gap:15px;background:#fff;border:1px solid var(--line);
 border-radius:12px;padding:17px 20px;margin:0 0 9px;align-items:start;box-shadow:0 2px 5px #203a5408;}
.rank-no {background:#edf4f6;color:#2e5963;width:32px;height:32px;border-radius:9px;display:grid;place-items:center;font-size:12px;font-weight:760;}
.result-title {font-size:16px;font-weight:750;line-height:1.35;color:#193c4c;margin:0 0 6px;}
.result-title a {color:#193c4c!important;text-decoration:none!important;}
.result-title a:hover {text-decoration:underline!important;}
.result-snippet {font-size:13px;color:#4e6476;line-height:1.6;overflow-wrap:anywhere;}
.result-meta {display:flex;align-items:center;gap:9px;flex-wrap:wrap;font-size:11px;color:#738596;margin-top:9px;}
.result-meta a {color:#0f766e!important;font-weight:650;text-decoration:none;}
.score-box {background:#f3f8f8;border:1px solid #e0eceb;border-radius:8px;padding:8px 11px;min-width:84px;text-align:right;white-space:nowrap;}
.score-box .score-value {color:#12675f;font-size:17px;font-weight:760;font-variant-numeric:tabular-nums;}
.score-box .score-label {color:#607e81;font-size:10px;}
.rel-tag {background:#ddf6e9;color:#237b4b;padding:3px 7px;border-radius:5px;font-weight:650;}
.unknown-tag {background:#eff2f6;color:#66788d;padding:3px 7px;border-radius:5px;}
.notice {border:1px solid #cfe7e1;background:#eef8f5;border-radius:9px;padding:12px 15px;color:#2a625c;font-size:12.5px;line-height:1.55;margin:2px 0;}
.notice.warn {border-color:#ebddba;background:#fff9e9;color:#816426;}
.compare-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;align-items:start;}
.compare-col {border-radius:12px;background:white;border:1px solid var(--line);padding:0 12px 7px;min-width:0;}
.compare-top {padding:13px 3px 11px;border-bottom:1px solid var(--line);font-size:14px;font-weight:750;display:flex;gap:7px;align-items:center;}
.compare-hit {padding:11px 3px;border-bottom:1px solid #ecf0f4;min-height:91px;overflow-wrap:anywhere;}
.compare-hit:last-child {border-bottom:0;}
.compare-hit .result-title {font-size:13px;margin:4px 0;}
.compare-hit .result-meta {font-size:10.5px;margin-top:4px;}
.comparison-metrics {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:5px 0;}
.overlap-card {border:1px solid var(--line);border-radius:10px;background:#fff;padding:13px 15px;}
.overlap-card strong {font-size:22px;letter-spacing:-.5px;color:#1f4851;}
.overlap-card div {font-size:11.5px;color:#667d8c;margin-top:3px;}
.chart-card {background:white;border:1px solid var(--line);border-radius:12px;padding:19px 20px 13px;}
.legend {display:flex;gap:16px;flex-wrap:wrap;font-size:11.5px;color:#4d6476;margin:0 0 19px;}
.legend span {display:inline-flex;align-items:center;gap:6px;}
.swatch {width:9px;height:9px;border-radius:3px;display:inline-block;flex:none;}
.metric-group {display:grid;grid-template-columns:106px minmax(0,1fr);gap:16px;align-items:center;padding:13px 0;border-top:1px solid #edf1f5;}
.metric-label {font-size:12px;font-weight:700;color:#334e61;}
.bar-stack {display:grid;gap:6px;}
.bar-row {display:grid;grid-template-columns:minmax(0,1fr) 48px;gap:10px;align-items:center;}
.bar-track {background:#edf2f5;height:13px;border-radius:4px;overflow:hidden;}
.bar-fill {height:100%;border-radius:4px;}
.bar-num {color:#3a5365;font-size:11.5px;font-weight:680;text-align:right;font-variant-numeric:tabular-nums;}
.chart-scale {display:flex;justify-content:space-between;color:#7a8d9d;font-size:10.5px;margin:9px 58px 0 122px;}
.step-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:9px;margin:5px 0;}
.step {background:white;border:1px solid var(--line);border-radius:10px;padding:14px;}
.step b {font-size:13px;display:block;color:#173c48;margin-bottom:6px;}
.step span {font-size:11.5px;line-height:1.5;color:#607688;}
.step-num {font-size:10px!important;font-weight:750;color:#087f75!important;display:block;margin-bottom:6px;}
[data-testid="stDataFrame"] {border:1px solid var(--line);border-radius:10px;overflow:hidden;background:white;}
[data-testid="stExpander"] {background:white!important;border-radius:9px;}
[data-testid="stMain"] [data-testid="stAlert"] p {color:#17273a!important;}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] a {color:#0f766e;}
[data-testid="stMain"] [data-testid="stDownloadButton"] button {background:white!important;color:#254759!important;border:1px solid #cbdbe3!important;}
#MainMenu, footer {visibility:hidden;}
@media(max-width:850px) {
 .block-container {padding:1.4rem 1rem 2rem!important;}
 .pagehead {align-items:flex-start;flex-direction:column;}
 .stats,.method-grid,.compare-grid,.step-grid,.comparison-metrics {grid-template-columns:1fr;}
 .stat-card {min-height:68px;padding:12px 15px;}
 .result-card {grid-template-columns:28px minmax(0,1fr);padding:13px;gap:9px;}
 .score-box {grid-column:2;justify-self:start;text-align:left;}
 .metric-group {grid-template-columns:1fr;gap:7px;}
 .chart-scale {margin-left:0;}
}
</style>
""",unsafe_allow_html=True)

def esc(x): return html_escape(str(x),quote=True)
def html_block(x): st.markdown(x,unsafe_allow_html=True)
def heading(title,sub,chip=''):
    html_block(f'<div class="pagehead"><div><h1>{esc(title)}</h1><p>{esc(sub)}</p></div>'
               +(f'<div class="context-chip"><i class="dot"></i>{esc(chip)}</div>' if chip else '')+'</div>')
def section(title,sub=''):
    html_block(f'<div class="section-title">{esc(title)}</div>'+ (f'<div class="section-desc">{esc(sub)}</div>' if sub else ''))
def stats(items):
    html_block('<div class="stats">'+''.join(f'<div class="stat-card"><div><div class="stat-value">{esc(v)}</div><div class="stat-label">{esc(l)}</div></div><div class="stat-icon">{esc(i)}</div></div>' for v,l,i in items)+'</div>')
def notice(msg,warn=False):
    html_block(f'<div class="notice{" warn" if warn else ""}">{esc(msg)}</div>')
def method_cards():
    html_block('<div class="method-grid">'+''.join(f'<div class="method-card"><span class="method-tag {kind}">{esc(label)}</span><div class="method-name">{esc(m)}</div><div class="method-desc">{esc(desc)}</div></div>' for m,(label,desc,kind) in METHOD_INFO.items())+'</div>')
def csv_bytes(data): return data.to_csv(index=False).encode('utf-8-sig')
def article_url(doc):
    url=str(doc['url'])
    p=urlparse(url)
    return esc(url) if p.scheme in ('http','https') and p.netloc else ''
def article_title(doc):
    url=article_url(doc); title=esc(doc['title'])
    return f'<a href="{url}" target="_blank" rel="noopener noreferrer">{title} ↗</a>' if url else title
def find_qrel(q):
    return next((set(ids.split(';')) for _,query,ids,_ in EVALUATION_QUERIES if q.strip().casefold()==query.casefold()),None)
def rel_badge(doc,rel):
    if rel is None: return ''
    return '<span class="rel-tag">Relevan (qrels)</span>' if str(doc['doc_id']) in rel else '<span class="unknown-tag">Belum berlabel relevan</span>'
def score_label(method):
    return {'BM25':'Skor BM25','Semantic Search':'Cosine similarity','Hybrid RRF':'Skor RRF'}[method]
def show_results(ranking,df,k,method,query):
    selected=ranking[:k]
    if not selected:
        notice('Tidak ada dokumen dengan skor kecocokan positif. Coba kata kunci lain.',True);return
    rel=find_qrel(query)
    cards=[]
    for n,(idx,score) in enumerate(selected,1):
        doc=df.iloc[idx]
        words=' '.join(str(doc['content']).split())
        summary=esc(words[:360]+('…' if len(words)>360 else ''))
        url=article_url(doc)
        cards.append(f'<article class="result-card"><div class="rank-no">{n:02d}</div><div>'
                     f'<div class="result-title">{article_title(doc)}</div>'
                     f'<div class="result-snippet">{summary}</div><div class="result-meta">'
                     f'<span>{esc(doc["doc_id"])}</span><span>Wikipedia Bahasa Indonesia</span>{rel_badge(doc,rel)}'
                     +(f'<a href="{url}" target="_blank" rel="noopener noreferrer">Lihat artikel lengkap ↗</a>' if url else '')
                     +f'</div></div><div class="score-box"><div class="score-value">{score:.5f}</div>'
                     f'<div class="score-label">{score_label(method)}</div></div></article>')
    html_block(''.join(cards))
def result_csv(ranking,df,k):
    return pd.DataFrame([{'rank':j,'doc_id':df.iloc[i]['doc_id'],'title':df.iloc[i]['title'],'score':s,'url':df.iloc[i]['url']} for j,(i,s) in enumerate(ranking[:k],1)])
def rank_comparison(query,df,k,ranks):
    rel=find_qrel(query); columns=[]
    for m in METHODS:
        color=COLORS[m]
        hits=[]
        for n,(idx,score) in enumerate(ranks[m][:k],1):
            doc=df.iloc[idx]
            hits.append(f'<div class="compare-hit"><div class="small-label">#{n} · {esc(doc["doc_id"])}</div>'
                        f'<div class="result-title">{article_title(doc)}</div><div class="result-meta">'
                        f'{score:.5f} · {score_label(m)} {rel_badge(doc,rel)}</div></div>')
        columns.append(f'<div class="compare-col"><div class="compare-top"><i class="swatch" style="background:{color}"></i>{esc(m)}</div>'
                       +(''.join(hits) if hits else '<div class="compare-hit">Tidak ada hasil positif.</div>')+'</div>')
    html_block('<div class="compare-grid">'+''.join(columns)+'</div>')
def evaluation_chart(summary):
    rows=summary.set_index('metode')
    legend='<div class="legend">'+''.join(f'<span><i class="swatch" style="background:{COLORS[m]}"></i>{esc(m)}</span>' for m in METHODS)+'</div>'
    groups=[]
    for metric in METRICS:
        bars=[]
        for m in METHODS:
            value=float(rows.loc[m,metric]); color=COLORS[m]
            bars.append(f'<div class="bar-row"><div class="bar-track"><div class="bar-fill" style="width:{max(0,min(100,value*100)):.4f}%;background:{color}"></div></div><div class="bar-num">{value:.4f}</div></div>')
        groups.append(f'<div class="metric-group"><div class="metric-label">{metric}</div><div class="bar-stack">'+''.join(bars)+'</div></div>')
    html_block('<div class="chart-card">'+legend+''.join(groups)+'<div class="chart-scale"><span>0</span><span>0.25</span><span>0.50</span><span>0.75</span><span>1.0</span></div></div>')

try:
    docs=load_data()
except Exception as e:
    st.error(f'Dataset gagal dibaca: {e}')
    st.stop()

with st.sidebar:
    html_block('<div class="brand"><div class="brand-mark">C</div><div><div class="brand-name">CyberSearch</div><div class="brand-sub">Keamanan Siber · Tugas 3</div></div></div>')
    html_block('<div class="side-label">Navigasi</div>')
    page=st.radio('Navigasi',['Pencarian','Bandingkan','Evaluasi','Metodologi'],
                  key='page_menu',label_visibility='collapsed',
                  format_func=lambda x:{'Pencarian':'⌕  Pencarian','Bandingkan':'⇄  Bandingkan','Evaluasi':'▥  Evaluasi','Metodologi':'▤  Metodologi'}[x])
    html_block(f'<div class="side-meta"><b>Koleksi penelitian</b>{len(docs)} artikel Wikipedia ID<br>{len(EVALUATION_QUERIES)} query uji · 3 metode<br><br><b>Temu Kembali Informasi</b>Universitas Muhammadiyah Malang</div>')

if page=='Pencarian':
    heading('Pencarian dokumen','Temukan artikel keamanan siber berdasarkan kata kunci atau kemiripan konteks.','Korpus Wikipedia ID')
    stats([(len(docs),'Dokumen dalam koleksi','▤'),('3','Metode pencarian','⇄'),('384','Dimensi embedding','◈')])
    if 'search_query' not in st.session_state: st.session_state['search_query']='serangan ransomware'
    def set_query(value): st.session_state['search_query']=value
    section('Temukan informasi')
    with st.form('search_form'):
        q=st.text_input('Query pencarian',key='search_query',placeholder='Contoh: autentikasi dua faktor')
        a,b,c=st.columns([3,1,1.35],vertical_alignment='bottom')
        with a: method=st.selectbox('Metode pencarian',METHODS,index=1,key='search_method')
        with b: k=st.selectbox('Top-K',[5,10],key='search_k')
        with c: run=st.form_submit_button('Cari dokumen',type='primary',use_container_width=True)
    html_block('<div class="small-label">Coba query dari eksperimen</div>')
    qcols=st.columns(3)
    for col,example in zip(qcols,['serangan ransomware','autentikasi dua faktor','keamanan jaringan firewall']):
        with col:
            st.button(example,on_click=set_query,args=(example,),key='example_'+example,use_container_width=True)
    if run:
        st.session_state.pop('search_result',None)
        if not q.strip():
            st.warning('Masukkan query terlebih dahulu.')
        else:
            try:
                start=time.perf_counter()
                with st.spinner('Mencari dokumen di dalam koleksi...'):
                    if method=='BM25':
                        raw,_=fingerprint_json(docs); inv,lens,avgdl=prepare_bm25(raw)
                        ranking=rank_bm25(q,inv,lens,avgdl,len(docs),k)
                    else:
                        system=prepare_retrieval(docs)
                        if method=='Semantic Search':
                            _,_,_,_,owners,model,emb=system
                            ranking=rank_semantic(q,model,emb,owners,len(docs),k)
                        else: ranking=all_rankings(q,docs,system)[method][:k]
                st.session_state['search_result']=(q,method,k,ranking,time.perf_counter()-start)
            except Exception as e: st.error(f'Pencarian gagal: {e}')
    if 'search_result' in st.session_state:
        query,chosen,limit,ranking,elapsed=st.session_state['search_result']
        section(f'Hasil pencarian: “{query}”',f'{len(ranking[:limit])} dokumen · {chosen} · Top-{limit} · {elapsed:.2f} detik (termasuk persiapan jika diperlukan)')
        if find_qrel(query) is not None:
            st.caption('Label relevansi berdasarkan ground truth awal notebook; dokumen yang belum berlabel masih mungkin relevan.')
        show_results(ranking,docs,limit,chosen,query)
        st.download_button('Unduh hasil pencarian (.csv)',csv_bytes(result_csv(ranking,docs,limit)),file_name='hasil_pencarian_tugas3.csv',mime='text/csv')
    else:
        html_block('<div class="empty-state"><b>Mulai pencarian</b><div>Masukkan query dan pilih metode. Hasil Top-K akan menampilkan judul, ID dokumen, cuplikan isi, skor dan tautan sumber.</div></div>')
        section('Pilih cara pencarian')
        method_cards()

elif page=='Bandingkan':
    heading('Perbandingan metode','Lihat bagaimana tiga metode mengurutkan artikel untuk query yang sama.','3 metode · ranking')
    with st.form('compare_form'):
        a,b,c=st.columns([3,1,1.35],vertical_alignment='bottom')
        with a: query=st.text_input('Query pembanding',value='serangan ransomware',key='compare_query')
        with b: k=st.selectbox('Top-K',[5,10],key='compare_k')
        with c: compare=st.form_submit_button('Bandingkan',type='primary',use_container_width=True)
    if compare:
        if not query.strip(): st.warning('Masukkan query terlebih dahulu.')
        else:
            try:
                with st.spinner('Menghitung peringkat BM25, Semantic Search dan Hybrid RRF...'):
                    ranks=all_rankings(query,docs,prepare_retrieval(docs))
                st.session_state['compare_result']=(query,k,ranks)
            except Exception as ex: st.error(f'Perbandingan gagal: {ex}')
    if 'compare_result' in st.session_state:
        query,k,ranks=st.session_state['compare_result']
        section(f'Overlap Top-{k}',f'Query: “{query}” · Jumlah dokumen yang ditemukan oleh kedua metode.')
        sets={m:{i for i,_ in ranks[m][:k]} for m in METHODS}
        pairs=[('BM25 × Semantic',METHODS[0],METHODS[1]),('BM25 × Hybrid',METHODS[0],METHODS[2]),('Semantic × Hybrid',METHODS[1],METHODS[2])]
        html_block('<div class="comparison-metrics">'+''.join(f'<div class="overlap-card"><strong>{len(sets[a]&sets[b])}/{k}</strong><div>{label}</div></div>' for label,a,b in pairs)+'</div>')
        section('Ranking berdampingan')
        rank_comparison(query,docs,k,ranks)
        notice('Skor BM25, cosine similarity, dan RRF berbeda skala. Bandingkan peringkat dan relevansi, bukan besar skor mentah.')
        tbl=pd.DataFrame([{'Peringkat':n+1,**{m:f'{docs.iloc[ranks[m][n][0]]["doc_id"]} · {docs.iloc[ranks[m][n][0]]["title"]}' if n<len(ranks[m]) else '—' for m in METHODS}} for n in range(k)])
        st.download_button('Unduh perbandingan (.csv)',csv_bytes(tbl),file_name='perbandingan_tugas3.csv',mime='text/csv')
    else:
        method_cards()
        html_block('<div class="empty-state"><b>Bandingkan hasil secara langsung</b><div>Jalankan query yang sama untuk melihat persamaan dokumen, perbedaan peringkat dan skor asli ketiga metode.</div></div>')

elif page=='Evaluasi':
    heading('Evaluasi retrieval','Perbandingan kinerja tiga metode pada 10 query dan ground truth yang sama.','10 query · 4 metrik')
    section('Ringkasan eksperimen')
    st.caption('Hasil notebook Colab yang sudah dijalankan ditampilkan sebagai acuan. Gunakan tombol berikut untuk menghitung ulang pada aplikasi.')
    if st.button('Hitung ulang evaluasi',type='primary',key='run_eval'):
        try:
            with st.spinner('Menghitung 10 query dengan tiga metode...'):
                metrics,summary,details=evaluate_queries(docs,prepare_retrieval(docs))
            st.session_state['evaluation_live']=(metrics,summary,details)
        except Exception as ex: st.error(f'Evaluasi gagal: {ex}')
    live=st.session_state.get('evaluation_live')
    summary=live[1] if live is not None else NOTEBOOK_SUMMARY
    source='Hasil perhitungan aplikasi' if live is not None else 'Output aktual notebook Colab (acuan)'
    best=summary.loc[summary['Precision@5'].idxmax()]
    stats([(best['metode'],'Metode terbaik berdasarkan P@5','▥'),(f'{best["Precision@5"]:.4f}','Precision@5 terbaik','✓'),(len(EVALUATION_QUERIES),'Query evaluasi yang sama','▤')])
    section('Perbandingan seluruh metrik',source+' · Rata-rata 10 query')
    evaluation_chart(summary)
    st.dataframe(summary.assign(**{m:summary[m].map(lambda v:f'{v:.4f}') for m in METRICS}),hide_index=True,use_container_width=True)
    st.download_button('Unduh tabel ringkasan (.csv)',csv_bytes(summary),file_name='evaluasi_ringkasan.csv',mime='text/csv')
    if live is not None:
        ref=NOTEBOOK_SUMMARY.set_index('metode')[METRICS]
        curr=summary.set_index('metode')[METRICS].reindex(ref.index)
        if np.allclose(curr.to_numpy(),ref.to_numpy(),atol=0.000051,rtol=0):
            notice('Hasil evaluasi aplikasi cocok dengan output notebook hingga empat angka desimal.')
        else:
            notice('Hasil aplikasi berbeda dari notebook. Periksa versi model, pustaka dan dataset sebelum mengubah laporan.',True)
        with st.expander('Detail metrik per query'):
            st.dataframe(live[0].assign(**{m:live[0][m].map(lambda v:f'{v:.4f}') for m in METRICS}),hide_index=True,use_container_width=True)
            st.download_button('Unduh hasil per query (.csv)',csv_bytes(live[0]),file_name='evaluasi_per_query.csv',mime='text/csv')
    with st.expander('Ground truth — 10 query'):
        ground=pd.DataFrame([{'ID':q,'Query':x,'Dokumen relevan':ids,'Keterangan':note} for q,x,ids,note in EVALUATION_QUERIES])
        st.dataframe(ground,hide_index=True,use_container_width=True)
        st.download_button('Unduh ground truth (.csv)',csv_bytes(ground),file_name='ground_truth_tugas3.csv',mime='text/csv')
    with st.expander('Cara membaca metrik'):
        st.markdown('**Precision@5:** proporsi hasil relevan dari lima dokumen teratas.  \n**Recall@5:** proporsi dokumen relevan yang ditemukan dari seluruh ground truth.  \n**MRR@10:** rata-rata kebalikan posisi hasil relevan pertama.  \n**MAP@10:** rata-rata average precision sampai peringkat ke-10.')
    notice('Ground truth merupakan label relevansi awal, bukan anotasi lengkap semua dokumen. Kesimpulan hanya berlaku pada koleksi dan query uji ini.',True)

else:
    heading('Metodologi & dataset','Konfigurasi sistem dan koleksi dokumen sesuai eksperimen notebook.','Konfigurasi Tugas 3')
    raw,_=fingerprint_json(docs)
    chunks,owners=chunk_corpus(raw)
    stats([(len(docs),'Artikel unik','▤'),(f'{len(chunks):,}'.replace(',','.'),'Cuplikan teks (chunk)','◫'),('384','Dimensi embedding','◈')])
    section('Alur kerja sistem')
    steps=[('Persiapan data','Validasi ID, URL dan isi dokumen.'),('Representasi','BM25 index dan embedding per chunk.'),('Pencocokan','Skor BM25, cosine dan RRF.'),('Ranking & evaluasi','Top-5 / Top-10 dan empat metrik.')]
    html_block('<div class="step-grid">'+''.join(f'<div class="step"><span class="step-num">TAHAP {i}</span><b>{esc(title)}</b><span>{esc(desc)}</span></div>' for i,(title,desc) in enumerate(steps,1))+'</div>')
    section('Metode yang digunakan')
    method_cards()
    section('Konfigurasi eksperimen')
    def installed(pkg):
        try: return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError: return 'Belum terpasang'
    params=pd.DataFrame([
        ('Model',MODEL_NAME),('Dimensi embedding','384; normalisasi L2'),
        ('Chunk','68 kata · overlap 12 · maksimal 12 per dokumen'),('Tokenizer','Batas token sesuai model; pemotongan eksplisit seperti notebook'),
        ('Batch embedding','32'),('BM25','k1 = 1.2; b = 0.75'),('Hybrid RRF','k = 60; Top-50 kandidat per metode'),
        ('Evaluasi','Precision@5, Recall@5, MRR@10, MAP@10'),
        ('Sentence Transformers (aplikasi)',installed('sentence-transformers')),('PyTorch (aplikasi)',installed('torch'))
    ],columns=['Parameter','Konfigurasi'])
    st.dataframe(params,hide_index=True,use_container_width=True)
    section('Jelajahi koleksi artikel','Cari judul atau ID dokumen; buka sumber asli melalui tabel.')
    term=st.text_input('Filter judul / ID',placeholder='Contoh: ransomware atau D67')
    view=docs[['doc_id','title','url','crawl_date']].copy()
    if term.strip(): view=view[view['title'].str.contains(term,case=False,regex=False)|view['doc_id'].str.contains(term,case=False,regex=False)]
    st.caption(f'{len(view)} artikel ditampilkan.')
    st.dataframe(view,hide_index=True,use_container_width=True,column_config={'url':st.column_config.LinkColumn('Sumber'),'title':st.column_config.TextColumn('Judul'),'doc_id':'ID dokumen','crawl_date':'Tanggal crawling'})
    st.download_button('Unduh daftar artikel (.csv)',csv_bytes(view),file_name='daftar_artikel.csv',mime='text/csv')

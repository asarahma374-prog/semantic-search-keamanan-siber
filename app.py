"""Prototipe Tugas 3: pencarian BM25, Semantic Search, dan Hybrid RRF.
Jalankan: streamlit run app.py dari root repository.
Model akan diunduh saat dijalankan untuk pertama kali. Aplikasi memerlukan internet pertama kali.
"""
from pathlib import Path
from collections import Counter,defaultdict
import sys,math,hashlib
from io import StringIO
import numpy as np
import pandas as pd
import streamlit as st

BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from preprocessing_tugas2_original import process
MODEL_NAME='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
CHUNK_WORDS=68;CHUNK_OVERLAP=12;MAX_CHUNKS=12
RRF_K=60;RRF_POOL=50

st.set_page_config(page_title='CyberSearch | Tugas 3',page_icon='🔎',layout='wide', initial_sidebar_state='collapsed')

@st.cache_data(show_spinner=False)
def load_data():
    file=BASE/'dataset_crawling_ir.csv'
    df=pd.read_csv(file,dtype=str).fillna('')
    needed=['doc_id','title','url','content','crawl_date']
    if not set(needed).issubset(df.columns):raise ValueError('Kolom CSV tidak lengkap')
    df=df.drop_duplicates('url').drop_duplicates('content').reset_index(drop=True)
    if len(df)<100:raise ValueError('Minimal 100 dokumen diperlukan')
    return df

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
    arr=model.encode(chunks,batch_size=24,show_progress_bar=False,
                     normalize_embeddings=True,convert_to_numpy=True)
    return arr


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
    if emb.shape[0]!=len(chunks) or emb.shape[1]<=0:
        raise ValueError('Jumlah embedding tidak cocok dengan koleksi chunk.')
    return (inv,lens,avgdl,chunks,owners,model,emb)


def all_rankings(query,df,system,pool=50):
    inv,lens,avgdl,chunks,owners,model,emb=system
    n=len(df)
    bm=rank_bm25(query,inv,lens,avgdl,n,max(pool,RRF_POOL))
    sem=rank_semantic(query,model,emb,owners,n,max(pool,RRF_POOL))
    hy=rank_hybrid(bm,sem,max(pool,RRF_POOL))
    return {'BM25':bm,'Semantic Search':sem,'Hybrid RRF':hy}


def show_results(ranking, df, k=5, compact=False):
    if not ranking:
        st.info('Tidak ditemukan dokumen dengan skor kecocokan positif.')
        return
    for order, (idx, score) in enumerate(ranking[:k], 1):
        doc = df.iloc[idx]
        title = html_escape(str(doc['title']))
        ident = html_escape(str(doc['doc_id']))
        words = ' '.join(str(doc['content']).split())
        snippet = html_escape(words[:180 if compact else 330])
        st.markdown(f'''<div class="result-item"><div class="result-num">{order:02d}</div>
          <div class="result-body"><div class="result-name">{title}</div>
          <div class="result-summary">{snippet}{'…' if len(words)> (180 if compact else 330) else ''}</div>
          <div class="result-caption">{ident} &nbsp; · &nbsp; Skor {score:.5f}</div></div></div>''',
          unsafe_allow_html=True)
        url = str(doc['url'])
        if url.startswith('https://') or url.startswith('http://'):
            st.markdown(f'[Buka sumber artikel]({url})')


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
        if not relevant:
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


# ---------------------------------------------------------------
# CyberSearch UI 2026: redesign visual only.
# All retrieval methods, 10 queries/qrels, and 4 metric formulas
# remain identical to the original notebook-compatible version.
# ---------------------------------------------------------------
from html import escape as html_escape
from io import StringIO

st.markdown("""
<style>
:root {--accent:#f36b2a;--paper:#fbfaf8;--ink:#141414;--muted:#5f6368;}
[data-testid="stAppViewContainer"] {background:#fcfbf9;color:#181818;}
[data-testid="stHeader"] {background:transparent;}
[data-testid="stSidebar"] {display:none;}
.block-container {max-width:1440px; padding:1.25rem 2rem 4rem;}
[data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] li,
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2,
[data-testid="stAppViewContainer"] h3 {color:#1b1b1b;}
#MainMenu, footer {visibility:hidden;}
.nav-word {font-size:1.08rem;font-weight:800;letter-spacing:-.04em;margin:0;padding:8px 0;}
.nav-word span {color:#f36b2a;}
.big-title {font-weight:780;font-size:clamp(2.5rem,6vw,5.4rem);line-height:1.04;letter-spacing:-.065em;color:#161616; margin:2rem 0 .7rem;}
.subhead {font-size:1.04rem;color:#626262;max-width:760px;line-height:1.7;margin-bottom:1.2rem;}
.hero-dark {background:radial-gradient(ellipse at 85% 0%,#d65d22 0%,#4c2a1f 26%,transparent 57%),linear-gradient(115deg,#0e0e0e,#222 90%);padding:clamp(25px,5vw,65px);border-radius:24px;color:white;margin:1rem 0 1.5rem;}
.hero-dark .eyebrow {color:#ff9c66;font-size:.75rem;font-weight:750;letter-spacing:.18em;text-transform:uppercase;}
.hero-dark .big-title {color:white;max-width:900px;margin:1.1rem 0;}
.hero-dark p {color:#d5d5d5;font-size:1rem;line-height:1.7;max-width:700px;}
.kicker {text-transform:uppercase;font-size:.75rem;font-weight:750;color:#b44c19;letter-spacing:.18em;margin-top:1rem;}
.stat {background:#fff;border:1px solid #e6e3e1;border-radius:15px;padding:1.1rem 1.35rem;margin:.45rem 0;min-height:100px;}
.stat strong {display:block;font-size:2rem;letter-spacing:-.05em;color:#161616;}
.stat span {color:#686868;font-size:.86rem;}
.result-item {border-bottom:1px solid #dedad7;padding:1.15rem .4rem;display:flex;align-items:start;gap:1.6rem;background:transparent;}
.result-num {font-size:2.15rem;min-width:48px;font-weight:700;color:#f36b2a;letter-spacing:-.07em;}
.result-body {flex:1;min-width:0;}.result-name {font-size:1.12rem;font-weight:750;color:#171717;}
.result-summary {font-size:.87rem;color:#565656;line-height:1.65;margin-top:.3rem;}
.result-caption {color:#898989;font-size:.74rem;margin-top:.4rem;}
.info-note {padding:.9rem 1.1rem;border-left:3px solid #f36b2a;background:#fff3eb;color:#503526;border-radius:4px;line-height:1.7;margin:1rem 0;}
.box-light {background:#fff;border:1px solid #e3e0de;border-radius:15px;padding:1.2rem 1.4rem;margin:.5rem 0;min-height:120px;}
.box-light h4 {font-size:1.1rem;color:#161616;font-weight:780;margin:0 0 9px;}
.box-light p {color:#666;font-size:.87rem;line-height:1.65;}
[data-testid="stRadio"] div[role="radiogroup"] {gap:.35rem;flex-wrap:wrap;}
[data-testid="stRadio"] label {border-radius:999px;padding:.35rem .9rem;background:#f3f0ed;border:1px solid #e5e0dd;}
[data-testid="stRadio"] label:has(input:checked) {background:#181818;border-color:#181818;}
[data-testid="stRadio"] label:has(input:checked) p {color:white !important;}
[data-testid="stForm"] {border:1px solid #e5e0dd;background:#fff;border-radius:18px;padding:1.2rem 1.3rem;}
div.stButton button[kind="primary"], div[data-testid="stFormSubmitButton"] button[kind="primary"] {background:#f36b2a;border-color:#f36b2a;color:#111;font-weight:780;border-radius:11px;}
[data-testid="stMetric"] {background:white;border:1px solid #e5e0dd;border-radius:13px;padding:1rem;}
[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden;}
.stTabs [data-baseweb="tab-list"] {gap:1.25rem;}
.stTabs [data-baseweb="tab-highlight"] {background-color:#f36b2a;}
.stTabs [aria-selected="true"] {color:#f36b2a;}
.footer-note {margin-top:3rem;padding-top:1.2rem;border-top:1px solid #ddd;color:#787878;font-size:.8rem;}
@media(max-width:720px){.block-container{padding:.7rem .8rem 2rem}.hero-dark{border-radius:14px}.result-item{gap:.8rem}.result-num{min-width:34px;font-size:1.6rem}}
</style>
""", unsafe_allow_html=True)

PAGES=['Pencarian','Bandingkan','Evaluasi','Metodologi']
logo, nav = st.columns([1.4,4.6], vertical_alignment='center')
with logo:
    st.markdown('<div class="nav-word"><span>▥</span> CyberSearch <small style="color:#868686;font-size:.64rem;font-weight:500">/ Tugas 3</small></div>',unsafe_allow_html=True)
with nav:
    page=st.radio('Menu',PAGES,horizontal=True,label_visibility='collapsed',key='page_menu')

try:
    docs=load_data()
except Exception as e:
    st.error(f'Dataset gagal dibaca: {e}')
    st.stop()


def section_title(tag,title,desc=''):
    st.markdown(f'<div class="kicker">{html_escape(tag)}</div><div class="big-title">{html_escape(title)}</div><div class="subhead">{html_escape(desc)}</div>',unsafe_allow_html=True)

def stat(label,number):
    st.markdown(f'<div class="stat"><strong>{html_escape(str(number))}</strong><span>{html_escape(label)}</span></div>',unsafe_allow_html=True)

def csv_bytes(data):
    return data.to_csv(index=False).encode('utf-8-sig')

if page=='Pencarian':
    st.markdown("""<div class="hero-dark"><div class="eyebrow">MODERN INFORMATION RETRIEVAL · KEAMANAN SIBER</div>
      <div class="big-title">Telusuri arsip<br>keamanan siber.</div>
      <p>148 artikel Wikipedia Bahasa Indonesia. Temukan dokumen dengan pencocokan istilah,
      representasi semantik, atau gabungan peringkat.</p></div>""", unsafe_allow_html=True)
    with st.form('search_form'):
        q=st.text_input('Kata kunci',value='serangan ransomware',placeholder='Contoh: serangan ransomware')
        a,b=st.columns([2,1])
        with a:method=st.radio('Metode',['BM25','Semantic Search','Hybrid RRF'],horizontal=True)
        with b:k=st.selectbox('Jumlah hasil',[5,10])
        run=st.form_submit_button('Cari artikel →',type='primary',use_container_width=True)
    st.caption('Coba kueri: serangan ransomware · autentikasi dua faktor · keamanan jaringan firewall · hash kriptografi kata sandi')
    if run and q.strip():
        try:
            with st.spinner('Menjalankan retrieval pada korpus yang sama...'):
                ranks=all_rankings(q,docs,prepare_retrieval(docs))
            st.session_state['search_view']=(q,method,k,ranks)
        except Exception as ex: st.error(f'Pencarian gagal: {ex}')
    elif run: st.warning('Masukkan kata kunci terlebih dahulu.')
    if 'search_view' in st.session_state:
        query,method,k,ranks=st.session_state['search_view']
        st.markdown(f'### Hasil untuk “{html_escape(query)}”')
        st.caption(f'{k} artikel teratas menurut {method}; skor tidak dapat dibandingkan antar metode.')
        show_results(ranks[method],docs,k)
        export=pd.DataFrame([{'rank':j,'doc_id':docs.iloc[i]['doc_id'],'title':docs.iloc[i]['title'],
                              'score':s,'url':docs.iloc[i]['url']} for j,(i,s) in enumerate(ranks[method][:k],1)])
        st.download_button('Unduh hasil (.csv)',csv_bytes(export),file_name='hasil_pencarian_tugas3.csv',mime='text/csv')
    else:
        st.markdown('<div class="info-note">Masukkan kueri dan tekan <b>Cari artikel</b>. Model Transformer akan dimuat saat pencarian pertama.</div>',unsafe_allow_html=True)

elif page=='Bandingkan':
    section_title('PERBANDINGAN RANKING','Satu kueri, tiga metode.',
                  'Bandingkan dokumen Top-5 atau Top-10 dari BM25, Semantic Search, dan Hybrid RRF menggunakan query yang sama.')
    with st.form('compare_form'):
        query=st.text_input('Kueri pembanding',value='serangan ransomware')
        k=st.selectbox('Jumlah peringkat',[5,10])
        compare=st.form_submit_button('Bandingkan →',type='primary',use_container_width=True)
    if compare and query.strip():
        try:
            with st.spinner('Menghitung tiga peringkat...'):
                ranks=all_rankings(query,docs,prepare_retrieval(docs))
            st.session_state['compare_view']=(query,k,ranks)
        except Exception as ex:st.error(f'Perbandingan gagal: {ex}')
    elif compare: st.warning('Masukkan kueri terlebih dahulu.')
    if 'compare_view' in st.session_state:
        query,k,ranks=st.session_state['compare_view']
        st.markdown(f'### Hasil untuk “{html_escape(query)}”')
        a,b,c=st.columns(3)
        methods=['BM25','Semantic Search','Hybrid RRF']
        for col,method in zip([a,b,c],methods):
            with col:
                st.markdown(f'#### {method}')
                for n,(idx,score) in enumerate(ranks[method][:k],1):
                    doc=docs.iloc[idx]
                    st.markdown(f'<div class="box-light"><h4>{n:02d}. {html_escape(str(doc["title"]))}</h4>'
                                f'<p>{html_escape(str(doc["doc_id"]))} · Skor {score:.5f}</p></div>',unsafe_allow_html=True)
        set_b={i for i,_ in ranks['BM25'][:k]};set_s={i for i,_ in ranks['Semantic Search'][:k]}
        st.markdown(f'**{len(set_b & set_s)} dari {k} dokumen** sama antara BM25 dan Semantic Search.')
        table=pd.DataFrame([{'Peringkat':j+1,**{m: f'{docs.iloc[ranks[m][j][0]]["doc_id"]} · {docs.iloc[ranks[m][j][0]]["title"]}' if j<len(ranks[m]) else '—' for m in methods}} for j in range(k)])
        with st.expander('Lihat tabel ranking dan unduh CSV'):
            st.dataframe(table,hide_index=True,use_container_width=True)
            st.download_button('Unduh perbandingan (.csv)',csv_bytes(table),file_name='perbandingan_tugas3.csv',mime='text/csv')
        st.markdown('<div class="info-note">Angka skor BM25, cosine similarity, dan RRF berbeda skala. Bandingkan <b>urutan dan relevansi</b> artikel, bukan besar angka mentah.</div>',unsafe_allow_html=True)
    else: st.info('Masukkan kueri, lalu klik Bandingkan untuk menampilkan ranking aktual dari tiga metode.')

elif page=='Evaluasi':
    section_title('EVALUASI RETRIEVAL','Seberapa tepat tiap metode?',
                  'Eksperimen tetap: 10 query, 148 dokumen, label relevansi awal yang sama pada tiga metode.')
    st.markdown('<div class="info-note"><b>Catatan ilmiah:</b> qrels adalah penilaian relevansi awal berdasarkan judul dan isi artikel, belum anotasi menyeluruh. Jangan menganggap angka ini sebagai performa universal.</div>',unsafe_allow_html=True)
    ground=pd.DataFrame([{'query_id':q,'query':x,'ground_truth_doc_ids':ids,'keterangan':note} for q,x,ids,note in EVALUATION_QUERIES])
    with st.expander('Lihat 10 query beserta ground truth'):
        st.dataframe(ground,hide_index=True,use_container_width=True)
        st.download_button('Unduh query dan qrels (.csv)',csv_bytes(ground),file_name='queries_tugas3.csv',mime='text/csv')
    if st.button('Hitung evaluasi tiga metode',type='primary',use_container_width=True):
        try:
            with st.spinner('Memproses 10 query dan menghitung metrik dari ranking aktual...'):
                metrics,summary,details=evaluate_queries(docs,prepare_retrieval(docs))
            st.session_state['evaluation_view']=(metrics,summary,details)
        except Exception as ex:st.error(f'Evaluasi gagal: {ex}')
    if 'evaluation_view' in st.session_state:
        metrics,summary,details=st.session_state['evaluation_view']
        choices=['Precision@5','Recall@5','MRR@10','MAP@10']
        selected=st.radio('Pilih metrik',choices,horizontal=True)
        st.markdown(f'### {selected} · rata-rata 10 query')
        chart=summary[['metode',selected]].copy()
        st.bar_chart(chart.set_index('metode'),color='#f36b2a')
        st.markdown('### Tabel perbandingan seluruh metrik')
        st.dataframe(summary.style.format({m:'{:.4f}' for m in choices}),hide_index=True,use_container_width=True)
        with st.expander('Detail hasil per query'):
            st.dataframe(metrics.style.format({m:'{:.4f}' for m in choices}),hide_index=True,use_container_width=True)
            st.download_button('Unduh hasil evaluasi (.csv)',csv_bytes(metrics),file_name='evaluasi_tugas3.csv',mime='text/csv')
        st.markdown('<div class="info-note">Berdasarkan output notebook awal, BM25 unggul pada keempat metrik. Jika angka di aplikasi berbeda, jangan mengubah laporan sebelum memeriksa environment dan versi corpus.</div>',unsafe_allow_html=True)
    else:
        st.info('Klik Hitung evaluasi tiga metode. Tidak ada hasil angka yang ditampilkan sebelum benar-benar dihitung.')

else:
    section_title('METODOLOGI','Dari artikel menjadi ranking.',
                  'Rancangan eksperimen yang sama dengan notebook dan laporan Tugas 3. Tidak ada metode, corpus, atau query baru.')
    raw,_=fingerprint_json(docs)
    chunks,owners=chunk_corpus(raw)
    a,b,c,d=st.columns(4)
    with a:stat('Dokumen hasil crawling',len(docs))
    with b:stat('Chunk hasil pemotongan',len(chunks))
    with c:stat('Dimensi embedding',384)
    with d:stat('Query untuk evaluasi',len(EVALUATION_QUERIES))
    st.markdown('### Alur kerja')
    st.markdown('**CSV → validasi → normalisasi & chunking → BM25 / embedding Transformer → similarity → ranking → Top-k → evaluasi**')
    a,b,c=st.columns(3)
    with a:st.markdown('<div class="box-light"><h4>01 · BM25</h4><p>Inverted index dan pencocokan leksikal. k1=1,2; b=0,75, memakai preprocessing dari Tugas 2.</p></div>',unsafe_allow_html=True)
    with b:st.markdown('<div class="box-light"><h4>02 · Semantic Search</h4><p>Sentence Transformers multilingual, 384 dimensi, cosine similarity, dan skor chunk maksimum per dokumen.</p></div>',unsafe_allow_html=True)
    with c:st.markdown('<div class="box-light"><h4>03 · Hybrid RRF</h4><p>Menggabungkan dua peringkat dengan Reciprocal Rank Fusion (k=60), kandidat Top-50.</p></div>',unsafe_allow_html=True)
    st.markdown('### Parameter yang dipertahankan')
    settings=pd.DataFrame([
        ['Model','sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'],
        ['Jumlah artikel','148'],['Chunk','68 kata / overlap 12 / maksimum 12 per dokumen'],
        ['Embedding','384 dimensi, normalize_embeddings=True'],['BM25','k1=1.2; b=0.75'],
        ['RRF','k=60; pool Top-50 dari masing-masing metode'],
        ['Ground truth','10 query evaluasi awal dari notebook Tugas 3'],
        ['Evaluasi','Precision@5; Recall@5; MRR@10; MAP@10']
    ],columns=['Parameter','Konfigurasi'])
    st.dataframe(settings,hide_index=True,use_container_width=True)
    st.markdown('### Profil panjang artikel')
    lengths=docs['content'].astype(str).str.split().map(len)
    counts=pd.cut(lengths,bins=[0,200,400,700,1000,2000,float('inf')],
                  labels=['≤200','201–400','401–700','701–1.000','1.001–2.000','>2.000'],include_lowest=True).value_counts(sort=False)
    st.bar_chart(pd.DataFrame({'Jumlah dokumen':counts.values},index=counts.index.astype(str)),color='#f36b2a')
    st.caption('Proyeksi PCA dan metode TF-IDF tambahan sengaja tidak dimasukkan karena tidak menjadi bagian eksperimen final notebook.')

st.markdown('<div class="footer-note">CyberSearch · Tugas 3 Temu Kembali Informasi · Wikipedia Bahasa Indonesia · 148 dokumen · 10 query</div>',unsafe_allow_html=True)

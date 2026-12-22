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

st.set_page_config(page_title='CyberSearch | Tugas 3',page_icon='🔎',layout='wide', initial_sidebar_state='expanded')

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


# -----------------------------------------------------------------------------
# Dashboard empat halaman. Inti BM25, semantic embedding, dan hybrid RRF di atas
# dipertahankan dari versi awal yang sudah berhasil di Streamlit Cloud.
# -----------------------------------------------------------------------------

from datetime import datetime
from html import escape as html_escape

# Ground truth awal dari queries_tugas3.csv yang digunakan dalam notebook Tugas 3.
# Ini adalah label penilaian awal (judul/awal isi), BUKAN anotasi menyeluruh.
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

st.markdown("""
<style>
  .block-container {max-width: 1350px; padding-top: 2rem; padding-bottom: 3.5rem;}
  div[data-testid='stSidebar'] {background-color: #111a28;}
  div[data-testid='stSidebar'] [data-testid='stMarkdownContainer'] p {line-height:1.55;}
  .brand-heading {font-size:1.22rem;font-weight:750;letter-spacing:-.035em;margin-bottom:0;}
  .brand-sub {font-size:.76rem;color:#92a3b8;margin-top:-.2rem;}
  .app-hero {background:linear-gradient(120deg,#15283a 0%,#0d1929 78%);
    border:1px solid #304356;border-radius:17px;padding:27px 30px;margin-bottom:20px;}
  .hero-kicker {font-size:.71rem;letter-spacing:.16em;text-transform:uppercase;
    color:#83c7be;font-weight:750;margin-bottom:9px;}
  .hero-title {font-size:2.02rem;font-weight:750;line-height:1.18;letter-spacing:-.045em;color:#f5f8fb;}
  .hero-text {color:#bccbd8;font-size:.91rem;margin-top:11px;max-width:780px;line-height:1.7;}
  .metric-tile {background:#142133;border:1px solid #2c4051;border-radius:13px;
    padding:17px 20px;margin:6px 0 12px 0;min-height:103px;}
  .metric-num {font-size:1.67rem;font-weight:750;color:#f4f8fa;letter-spacing:-.045em;}
  .metric-label {font-size:.76rem;color:#a6b6c6;margin-top:6px;}
  .plain-card {background:#132131;border:1px solid #2c4051;border-radius:13px;padding:20px 21px;min-height:144px;}
  .plain-card h4 {color:#f2f6f8;font-size:1rem;margin:0 0 8px 0;}
  .plain-card p {color:#b0c0cf;font-size:.86rem;line-height:1.65;margin:0;}
  .small-muted {color:#aab9c8;font-size:.83rem;line-height:1.6;}
  .section-flag {font-size:.74rem;font-weight:800;letter-spacing:.10em;color:#7dbeb8;text-transform:uppercase;margin-top:12px;}
  .search-result {background:rgba(19,33,49,.75);border:1px solid #304457;border-radius:12px;
    padding:15px 17px;margin:11px 0 6px 0;}
  .result-title {font-size:1rem;color:#ecf4f7;font-weight:700;line-height:1.4;}
  .result-meta {font-size:.75rem;color:#9bb2c7;margin-top:6px;}
  .result-snippet {font-size:.87rem;color:#c2ced8;line-height:1.62;margin-top:8px;}
  .pill-row {display:flex;gap:8px;flex-wrap:wrap;margin-top:13px;}
  .pill {font-size:.75rem;background:#183a42;border:1px solid #27545b;color:#afd9d6;
    border-radius:16px;padding:4px 9px;}
  @media(max-width:750px){.hero-title{font-size:1.5rem}.app-hero{padding:20px}}
</style>
""",unsafe_allow_html=True)

PAGES = ["Overview", "Search Engine", "Model Comparison", "Evaluation"]
with st.sidebar:
    st.markdown("<div class='brand-heading'>◈ CyberSearch</div><p class='brand-sub'>Modern IR · Tugas 3</p>", unsafe_allow_html=True)
    st.write("")
    page=st.radio("Navigasi",PAGES, index=0)
    st.divider()
    st.caption("DATASET")
    st.markdown("**Wikipedia Bahasa Indonesia**")
    st.caption("Domain: Keamanan Siber · 148 dokumen hasil crawling")
    st.divider()
    st.caption("METODE")
    st.caption("BM25  ·  Semantic Search  ·  Hybrid RRF")
    st.caption("Model: paraphrase-multilingual-MiniLM-L12-v2")
    st.caption("Ground truth evaluasi masih perlu validasi manual.")


def hero(kicker,title,description):
    st.markdown(
        f"<div class='app-hero'><div class='hero-kicker'>{html_escape(kicker)}</div>"
        f"<div class='hero-title'>{html_escape(title)}</div>"
        f"<div class='hero-text'>{html_escape(description)}</div></div>",
        unsafe_allow_html=True)


def tile(label,value):
    st.markdown(f"<div class='metric-tile'><div class='metric-num'>{html_escape(str(value))}</div>"
                f"<div class='metric-label'>{html_escape(label)}</div></div>",unsafe_allow_html=True)


def box_card(title,text):
    st.markdown(f"<div class='plain-card'><h4>{html_escape(title)}</h4>"
                f"<p>{html_escape(text)}</p></div>",unsafe_allow_html=True)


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


def show_results(ranking,df,k=5,prefix="results"):
    if not ranking:
        st.info('Tidak ada dokumen yang cocok dengan kata kunci tersebut.')
        return
    for position,(idx,score) in enumerate(ranking[:k],1):
        doc=df.iloc[idx]
        title=html_escape(str(doc['title']))
        snippet=' '.join(str(doc['content']).split())[:330]
        st.markdown(
            f"<div class='search-result'><div class='result-title'>{position:02d} · {title}</div>"
            f"<div class='result-meta'>ID: {html_escape(str(doc['doc_id']))} &nbsp;·&nbsp; "
            f"Skor: {score:.5f}</div><div class='result-snippet'>"
            f"{html_escape(snippet)}{'…' if len(str(doc['content']))>330 else ''}</div></div>",
            unsafe_allow_html=True)
        st.markdown(f"[Buka artikel sumber]({str(doc['url'])})")
    st.caption('Skor BM25, cosine, dan RRF memakai skala berbeda; bandingkan ranking atau metrik evaluasi, bukan besar skornya langsung.')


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


try:
    docs=load_data()
except Exception as e:
    st.error(f'Dataset gagal dibaca: {e}')
    st.stop()

if page=='Overview':
    hero('01 / Overview','Sistem pencarian artikel keamanan siber',
         'Koleksi artikel Wikipedia Bahasa Indonesia dengan tiga pendekatan retrieval: pencocokan kata, pencarian semantik, dan penggabungan ranking.')
    raw,finger=fingerprint_json(docs)
    chunks,owners=chunk_corpus(raw)
    c1,c2,c3,c4=st.columns(4)
    with c1:tile('Dokumen terindeks',len(docs))
    with c2:tile('Potongan teks (chunk)',len(chunks))
    with c3:tile('Dimensi embedding (model)',384)
    with c4:tile('Query evaluasi',len(EVALUATION_QUERIES))
    st.markdown('### Pendekatan sistem')
    a,b,c=st.columns(3)
    with a:box_card('BM25 · Lexical','Mencocokkan istilah pada query dengan dokumen berdasarkan TF, IDF, dan panjang dokumen.')
    with b:box_card('Semantic Search','Mengubah query dan artikel menjadi embedding; menghitung cosine similarity dan mengambil skor chunk terbaik per dokumen.')
    with c:box_card('Hybrid · RRF','Menggabungkan urutan hasil BM25 dan Semantic Search menggunakan reciprocal rank fusion, k=60.')
    st.markdown('### Alur pengolahan')
    st.markdown('**Dataset → preprocessing / chunking → inverted index / embedding → scoring → ranking → Top-k**')
    st.markdown('### Profil dokumen')
    lengths=docs['content'].astype(str).str.split().map(len)
    st.caption(f'Panjang artikel · rata-rata {lengths.mean():.0f} kata · median {lengths.median():.0f} kata · minimum {lengths.min()} kata')
    counts=pd.cut(lengths,bins=[0,200,400,700,1000,2000,float('inf')],
                  labels=['≤200','201–400','401–700','701–1.000','1.001–2.000','>2.000'],include_lowest=True).value_counts(sort=False)
    st.bar_chart(pd.DataFrame({'Dokumen':counts.values},index=counts.index.astype(str)))
    with st.expander('Dataset dan konfigurasi penelitian'):
        st.markdown('**Sumber:** Wikipedia Bahasa Indonesia, domain Keamanan Siber. **Pengayaan:** Hybrid Search (RRF).')
        st.code(MODEL_NAME)
        st.write(f'Chunk: {CHUNK_WORDS} kata, overlap {CHUNK_OVERLAP}, maksimum {MAX_CHUNKS} chunk/artikel.')
        st.write('BM25: k1=1,2; b=0,75. RRF: k=60, pool maksimum 50 dokumen per metode.')
        st.caption('Embedding semantik hanya dimuat saat halaman pencarian, perbandingan, atau evaluasi digunakan.')

elif page=='Search Engine':
    hero('02 / Search Engine','Cari dokumen berdasarkan kata atau makna',
         'Gunakan satu query, tentukan metode, kemudian periksa judul, skor, cuplikan isi, dan sumber artikel.')
    with st.form('search_form'):
        q=st.text_input('Kata kunci',value='serangan ransomware',placeholder='Contoh: autentikasi dua faktor')
        left,right=st.columns([2,1])
        with left: method=st.selectbox('Metode retrieval',['Semantic Search','BM25','Hybrid RRF'])
        with right: topk=st.selectbox('Jumlah hasil (Top-k)',[5,10])
        submitted=st.form_submit_button('Cari dokumen',type='primary',use_container_width=True)
    if submitted:
        if not q.strip():st.warning('Masukkan kata kunci terlebih dahulu.')
        else:
            try:
                with st.spinner('Memproses query dan menghitung ranking...'):
                    system=prepare_retrieval(docs)
                    rankings=all_rankings(q,docs,system)
                st.session_state['last_search']=(q,method,topk,rankings)
            except Exception as e:st.error(f'Pencarian gagal: {e}')
    if 'last_search' in st.session_state:
        q_last,m_last,k_last,r_last=st.session_state['last_search']
        st.markdown(f'### Hasil {m_last} · Top-{k_last}')
        st.caption(f'Query: {q_last}')
        show_results(r_last[m_last],docs,k_last,prefix="search")
    else:
        st.info('Masukkan kata kunci lalu klik **Cari dokumen**. Model akan dimuat pada pencarian pertama.')

elif page=='Model Comparison':
    hero('03 / Model Comparison','Satu query, tiga pendekatan',
         'Bandingkan peringkat BM25, Semantic Search, dan Hybrid RRF secara berdampingan. Ranking dapat berbeda walaupun query dan dataset sama.')
    with st.form('compare_form'):
        query=st.text_input('Query pembanding',value='serangan ransomware')
        k=st.selectbox('Jumlah peringkat yang dibandingkan',[5,10],key='comparison_k')
        clicked=st.form_submit_button('Bandingkan hasil',type='primary',use_container_width=True)
    if clicked:
        if not query.strip(): st.warning('Masukkan query terlebih dahulu.')
        else:
            try:
                with st.spinner('Menyiapkan ranking ketiga metode...'):
                    result=all_rankings(query,docs,prepare_retrieval(docs))
                st.session_state['last_comparison']=(query,k,result)
            except Exception as e:st.error(f'Perbandingan gagal: {e}')
    if 'last_comparison' in st.session_state:
        chosen,kchosen,allr=st.session_state['last_comparison']
        st.markdown(f'### Top-{kchosen} · {chosen}')
        table=[]
        for j in range(kchosen):
            row={'Peringkat':j+1}
            for method in ['BM25','Semantic Search','Hybrid RRF']:
                picks=allr[method]
                row[method]=(f"{docs.iloc[picks[j][0]]['doc_id']} · {docs.iloc[picks[j][0]]['title']}"
                             if j<len(picks) else '—')
            table.append(row)
        st.dataframe(pd.DataFrame(table),hide_index=True,use_container_width=True)
        set_b=set(i for i,_ in allr['BM25'][:kchosen]);set_s=set(i for i,_ in allr['Semantic Search'][:kchosen])
        same=len(set_b & set_s)
        a,b=st.columns(2)
        with a:st.metric('Dokumen sama pada BM25 vs Semantic',f'{same} / {kchosen}')
        with b:st.metric('Dokumen berbeda pada kedua daftar',f'{2*(kchosen-same)} entri')
        tabs=st.tabs(['BM25','Semantic Search','Hybrid RRF'])
        for tab,method in zip(tabs,['BM25','Semantic Search','Hybrid RRF']):
            with tab:
                show_results(allr[method][:kchosen],docs,kchosen,prefix=method.lower().replace(" ","_"))
        st.caption('Perbedaan ranking disebabkan pembobotan term, representasi embedding, dan penggabungan posisi hasil. Nilai skor antar metode tidak dibandingkan langsung.')
    else:
        st.info('Masukkan query yang sama untuk melihat tiga tabel ranking dari koleksi yang identik.')

else:  # Evaluation
    hero('04 / Evaluation','Evaluasi retrieval berbasis 10 query',
         'Uji BM25, Semantic Search, dan Hybrid RRF menggunakan dataset, query, ground truth, serta K yang sama. Hasil hanya berasal dari perhitungan aktual.')
    st.warning('Ground truth ini adalah label relevansi awal berdasarkan peninjauan judul dan isi artikel, bukan penilaian exhaustive. Tinjau manual sebelum finalisasi laporan.')
    ground=pd.DataFrame([dict(query_id=qid,query=query,ground_truth_doc_ids=ids,keterangan_penilaian=note)
                         for qid,query,ids,note in EVALUATION_QUERIES])
    with st.expander('Lihat 10 query dan dokumen relevan (ground truth)'):
        st.dataframe(ground,use_container_width=True,hide_index=True)
        st.download_button('Download query & ground truth (.csv)',ground.to_csv(index=False).encode('utf-8-sig'),
                           file_name='queries_tugas3_evaluasi_awal.csv',mime='text/csv')
    if st.button('Jalankan evaluasi semua metode',type='primary',use_container_width=True):
        try:
            with st.spinner('Menghitung embedding, ranking, dan metrik evaluasi 10 query...'):
                metrics,summary,details=evaluate_queries(docs,prepare_retrieval(docs))
            st.session_state['last_evaluation']=(metrics,summary,details)
        except Exception as e:st.error(f'Evaluasi gagal: {e}')
    if 'last_evaluation' in st.session_state:
        metrics,summary,details=st.session_state['last_evaluation']
        st.markdown('### Rata-rata performa pada 10 query')
        st.dataframe(summary.style.format({'Precision@5':'{:.4f}','Recall@5':'{:.4f}',
                                            'MRR@10':'{:.4f}','MAP@10':'{:.4f}'}),
                     hide_index=True,use_container_width=True)
        st.markdown('### Grafik perbandingan metrik')
        labels=['Precision@5','Recall@5','MRR@10','MAP@10']
        chart_df=summary.set_index('metode')[labels].T
        st.bar_chart(chart_df)
        st.markdown('### Detail evaluasi per query')
        st.dataframe(metrics.style.format({'Precision@5':'{:.3f}','Recall@5':'{:.3f}',
                                            'MRR@10':'{:.3f}','MAP@10':'{:.3f}'}),
                     hide_index=True,use_container_width=True)
        st.download_button('Download hasil evaluasi (.csv)',metrics.to_csv(index=False).encode('utf-8-sig'),
                           file_name='hasil_evaluasi_tugas3.csv',mime='text/csv')
        with st.expander('Penjelasan metrik dan batasan'):
            st.markdown('**Precision@5** = jumlah relevan di Top-5 / 5. **Recall@5** = jumlah relevan di Top-5 / semua dokumen relevan yang dilabel.')
            st.markdown('**MRR@10** = reciprocal rank dokumen relevan pertama di Top-10. **MAP@10** = rata-rata precision pada posisi relevan, dibagi min(total relevan,10).')
            st.caption('Skor evaluasi dapat berubah setelah ground truth diperbaiki. Nilai bukan klaim performa universal.')
    else:
        st.info('Klik **Jalankan evaluasi semua metode** untuk memperoleh tabel dan grafik dari model yang benar-benar dieksekusi.')

st.divider()
st.caption('CyberSearch · Tugas 3 Temu Kembali Informasi · Dataset Wikipedia Bahasa Indonesia · 148 dokumen')

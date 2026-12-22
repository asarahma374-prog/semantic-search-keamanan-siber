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

st.set_page_config(page_title='Pencarian Keamanan Siber | Tugas 3',page_icon='🔎',layout='wide')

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

st.title('Pencarian Artikel Keamanan Siber')
st.caption('Tugas 3 — Modern Information Retrieval | BM25 vs Semantic Search vs Hybrid RRF')
st.info('Pencarian didasarkan pada 148 artikel hasil crawling Wikipedia. Skor BM25, cosine, dan RRF memiliki skala berbeda sehingga tidak diperbandingkan langsung.')
try:
    docs=load_data()
    model=load_model()
    df_json=docs.to_json(orient='records',force_ascii=False)
    inv,lens,avgdl=prepare_bm25(df_json)
    chunks,owners=chunk_corpus(df_json)
    fingerprint=hashlib.sha256(df_json.encode()).hexdigest()[:16]
    embeddings=get_embeddings(fingerprint,MODEL_NAME,chunks)
    assert embeddings.shape[0]==len(chunks)
    st.success(f'Siap: {len(docs)} dokumen · {len(chunks)} chunk · {embeddings.shape[1]} dimensi embedding')
except Exception as e:
    st.error(f'Tidak dapat memuat model atau data: {e}')
    st.stop()

with st.form('search'):
    q=st.text_input('Query pencarian',value='serangan ransomware')
    c1,c2=st.columns(2)
    with c1: method=st.selectbox('Metode',['Semantic Search','BM25','Hybrid RRF'])
    with c2: topk=st.selectbox('Top-k',[5,10],index=0)
    submitted=st.form_submit_button('Cari',type='primary')

if submitted:
    if not q.strip():st.warning('Masukkan query terlebih dahulu.')
    else:
        bm=rank_bm25(q,inv,lens,avgdl,len(docs),max(RRF_POOL,topk))
        sem=rank_semantic(q,model,embeddings,owners,len(docs),max(RRF_POOL,topk))
        hits={'BM25':bm[:topk],'Semantic Search':sem[:topk],
              'Hybrid RRF':rank_hybrid(bm,sem,topk)}[method]
        st.subheader(f'{len(hits)} hasil untuk: {q}')
        for rank,(i,score) in enumerate(hits,1):
            doc=docs.iloc[i]
            st.markdown(f'**{rank}. {doc.title}** · `{doc.doc_id}` · Skor: `{score:.5f}`')
            st.link_button('Buka sumber artikel',doc.url)
            st.write(str(doc.content)[:360].replace('\n',' ')+'...')
            st.divider()
        if not hits:st.warning('Tidak ditemukan dokumen yang cocok dalam model ini.')
    st.caption('Semantic Search menggunakan kedekatan vektor, bukan pemahaman seperti manusia.')

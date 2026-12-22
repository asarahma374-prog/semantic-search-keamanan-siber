"""Prapemrosesan Bahasa Indonesia yang terukur, tanpa kebutuhan layanan daring.
Stemming berbasis aturan sederhana, bukan stemmer morfologis Sastrawi.
"""
import re, html, unicodedata
import pandas as pd

STOPWORDS = set('''yang dan di ke dari pada adalah merupakan untuk dengan dalam kepada sebagai atau serta telah oleh bahwa ini itu sebuah seorang satu beberapa tersebut dapat bisa akan telah juga ada tidak bukan agar karena maka namun tetapi jika saat ketika saatnya yaitu yakni dimana dimana antara tentang terhadap secara semua hanya lebih paling lalu setelah sebelum sudah sedang masih suatu tiap setiap masing selama termasuk hingga hingga melalui bagi bahkan tanpa serta pun nya para kami kita mereka kamu anda saya dia ia dirinya cukup telah sedang terus baik sangat masih lain lainnya apa siapa bagaimana kapan mengapa'''.split())
# Bentuk teknis dijaga agar tidak dirusak pemotongan imbuhan
ROOTS = {'serang','jaring','pelangi','berita','sejarah','selular','sering','sistem','siber','serang','sandi','peretas','pengguna'}
PROTECTED = set('''phishing ransomware malware spyware adware trojan rootkit botnet ddos dos sql xss csrf rsa md5 aes hmac ssh https http tls ssl firewall bitlocker kerberos webauthn captcha honeypot microsoft java python cyber siber hashing hash wifi spam lockbit petya'''.split())

def stem_id(token: str) -> str:
    """Stemming minimal: afiks lazim ID; tidak menyamai akurasi Sastrawi."""
    if token in PROTECTED or len(token) < 6 or not token.isalpha(): return token
    x=token
    for suffix in ('kannya', 'annya', 'kan', 'nya', 'lah', 'kah', 'pun', 'an'):
        if x.endswith(suffix) and len(x)-len(suffix) >= 4:
            x=x[:-len(suffix)]
            break
    if x in ROOTS:
        return x
    # Bentuk imbuhan ke-/ber-/ter-/per-/se-/di- dan bentuk asimilasi umum
    for prefix in ('memper', 'peng', 'meng', 'peny', 'meny', 'ber', 'ter', 'per', 'pem', 'pen', 'men', 'mem', 'pe', 'ke', 'se', 'di', 'me'):
        if x.startswith(prefix) and len(x)-len(prefix) >= 4:
            root=x[len(prefix):]
            if prefix in ('peny','meny'): root='s'+root
            elif prefix=='pem' and root[0] in 'aiueo':root='p'+root
            elif prefix=='pen' and root[0] in 'aiueo':root='t'+root
            elif prefix in ('peng','meng') and root[0] in 'aiueo':root='k'+root
            x=root;break
    return x

def normalize(text):
    text=html.unescape(str(text) if not pd.isna(text) else '')
    text=unicodedata.normalize('NFKC',text).lower()
    text=re.sub(r'https?://\S+|www\.\S+', ' ',text)
    return re.sub(r'[^a-z0-9]+',' ',text).strip()

def process(text):
    words=normalize(text).split()
    return [stem_id(t) for t in words if len(t)>1 and t not in STOPWORDS]

def load_and_process(csv_path):
    df=pd.read_csv(csv_path, dtype={'doc_id':str,'title':str,'url':str,'content':str,'crawl_date':str})
    required=['doc_id','title','url','content','crawl_date']
    if any(c not in df.columns for c in required):
        raise ValueError('Kolom wajib tidak lengkap: '+str(required))
    df=df.dropna(subset=required).copy()
    for c in required: df[c]=df[c].astype(str).str.strip()
    df=df[(df[required]!='').all(axis=1)].drop_duplicates(subset=['url']).drop_duplicates(subset=['content']).reset_index(drop=True)
    # Judul satu kali + isi, konsisten dengan pekerjaan Tugas 1
    df['raw_for_index']=df.title+' '+df.content
    df['tokens']=df.raw_for_index.map(process)
    df=df[df.tokens.map(bool)].reset_index(drop=True)
    df['processed_text']=df.tokens.map(' '.join)
    df['token_count']=df.tokens.map(len)
    return df

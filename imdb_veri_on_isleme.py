import json
import random
import pandas as pd

INPUT_PATH = r"C:\Users\zeyne\imdb_ml_proje\IMDB_reviews.json"
OUTPUT_PATH = r"C:\Users\zeyne\imdb_ml_proje\imdb_100k.csv.gz"
HEDEF_ADET = 100_000  # Transformer için 35_000 yapabilirsin
SEED = 42

random.seed(SEED)

# 1. Geçiş: Metinleri RAM'e almadan sadece satır numaralarını ve etiketleri topla
spoiler_idx = []
normal_idx = []

with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        row = json.loads(line)
        if not row.get("review_text", "").strip():
            continue
        if row.get("is_spoiler"):
            spoiler_idx.append(i)
        else:
            normal_idx.append(i)

toplam = len(spoiler_idx) + len(normal_idx)
spoiler_orani = len(spoiler_idx) / toplam

hedef_spoiler = round(HEDEF_ADET * spoiler_orani)
hedef_normal = HEDEF_ADET - hedef_spoiler

secilen_idx = set(
    random.sample(spoiler_idx, hedef_spoiler) +
    random.sample(normal_idx, hedef_normal)
)

# 2. Geçiş: Sadece seçilen satırların işine yarayan sütunlarını al
kayitlar = []
with open(INPUT_PATH, "r", encoding="utf-8") as f:
    for i, line in enumerate(f):
        if i in secilen_idx:
            row = json.loads(line)
            kayitlar.append({
                "movie_id": row.get("movie_id"),
                "is_spoiler": row.get("is_spoiler"),
                "review_summary": row.get("review_summary", ""),
                "review_text": row.get("review_text", "")
            })

# Sıralı yapıyı bozmak için karıştır
df = pd.DataFrame(kayitlar).sample(frac=1, random_state=SEED).reset_index(drop=True)

# Drive'a yüklemek için küçük ve hızlı formatta kaydet
# (pyarrow kurulu değilse: df.to_csv("imdb_100k.csv.gz", index=False))
df.to_parquet(OUTPUT_PATH, index=False)

# --- TEYİT ÇIKTILARI ---
print(f"Orijinal geçerli yorum sayısı : {toplam:,}")
print(f"Kaydedilen tam yorum sayısı   : {len(df):,}")
print(f"Farklı film sayısı            : {df['movie_id'].nunique():,}")
print(f"Boş yorum sayısı              : {df['review_text'].isna().sum()}")
print(f"Tekrar eden yorum sayısı      : {df['review_text'].duplicated().sum()}")
print("\nSınıf dağılımı (adet):")
print(df["is_spoiler"].value_counts())
print("\nSınıf dağılımı (oran):")
print(df["is_spoiler"].value_counts(normalize=True).round(4))
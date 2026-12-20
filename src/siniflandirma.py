"""
Klasik sınıflandırma modellerini haber verisinde karşılaştırır.

Üç model (kelime TF-IDF + LR, karakter TF-IDF + LR, karakter TF-IDF + SVM)
5 katlı gruplu çapraz doğrulama ile değerlendirilir. Aynı olayın farklı
sitelerdeki haberleri aynı gruba konduğu için eğitim ve test arasında
veri sızıntısı olmaz.

Kullanım:
    python src/siniflandirma.py
"""
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

VERI = Path(__file__).resolve().parent.parent / "data" / "haberler_etiketli.csv"


def grup_anahtari(metin: str) -> str:
    """Rakamları silip ilk 5 kelimeyi alır: aynı olayın haberleri aynı anahtarı alır."""
    metin = re.sub(r"\d+", "", metin.lower())
    return " ".join(metin.split()[:5])


def modeller():
    return {
        "Kelime TF-IDF + LR": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2)),
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Karakter TF-IDF + LR": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
            LogisticRegression(max_iter=1000, class_weight="balanced")),
        "Karakter TF-IDF + SVM": make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5)),
            LinearSVC(class_weight="balanced")),
    }


def main():
    df = pd.read_csv(VERI)
    df["grup"] = df["metin"].apply(grup_anahtari)
    print(f"{len(df)} haber, {df['etiket'].nunique()} sınıf, {df['grup'].nunique()} olay grubu\n")

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for ad, model in modeller().items():
        skor = cross_val_score(model, df["metin"], df["etiket"],
                               groups=df["grup"], cv=cv, scoring="f1_macro")
        print(f"{ad:<24} Macro F1 = {skor.mean():.3f} ± {skor.std():.3f}")


if __name__ == "__main__":
    main()

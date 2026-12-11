Veri Seti İndirme Linki: <https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset>

Bu proje, IMDb film yorumlarında spoiler içeren metinleri tespit etmek amacıyla geliştirilmiş klasik bir denetimli makine öğrenmesi çalışmasıdır. 
Kaggle IMDb Spoiler veri setinden sınıf ve film dağılımı korunarak oluşturulan 100.000 yorumluk örneklem üzerinde, veri sızıntısını önlemek için film bazlı
(`StratifiedGroupKFold`) eğitim, doğrulama ve test ayrımı uygulanmıştır. Metin temsili için başlık, gövde ve yorumun son %40'lık bölümüne yönelik 
TF-IDF vektörleri ile yorum uzunluğu, zamir oranları ve olay örgüsü ipuçlarını kapsayan 13 alana özgü öznitelik birleştirilmiş; Lojistik Regresyon, 
LinearSVC ve Ki-Kare öznitelik seçimi destekli LightGBM modelleri, çapraz doğrulamalı hiperparametre optimizasyonu öncesi ve sonrası Accuracy, Precision, Recall,
F1, PR-AUC ve ROC-AUC metrikleriyle karşılaştırılmıştır.

This project is a classical supervised machine learning study focused on detecting spoilers in IMDb movie reviews. Using a 100,000-review stratified sample from 
the Kaggle IMDb Spoiler dataset that preserves original class and movie distributions, a movie-grouped train/validation/test split (`StratifiedGroupKFold`) was 
applied to prevent data leakage. Text representations combine TF-IDF vectors for the review summary, body, and final 40% tail with 13 domain-specific features 
capturing review length, pronoun ratios, and plot cues. Logistic Regression, LinearSVC, and LightGBM (with Chi-square feature selection) were evaluated and 
compared before and after cross-validated hyperparameter optimization using Accuracy, Precision, Recall, F1, PR-AUC, and ROC-AUC.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier
customers = [
    {"customer_id": 1001, "credit_score": 610, "age": 45, "tenure": 3, "balance": 125000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 52000.0, "exited": 1},
    {"customer_id": 1002, "credit_score": 720, "age": 34, "tenure": 8, "balance": 54000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 88000.0, "exited": 0},
    {"customer_id": 1003, "credit_score": 680, "age": 29, "tenure": 4, "balance": 0.0, "num_products": 2, "has_credit_card": 0, "is_active_member": 1, "estimated_salary": 61000.0, "exited": 0},
    {"customer_id": 1004, "credit_score": 590, "age": 51, "tenure": 2, "balance": 98000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 47000.0, "exited": 1},
    {"customer_id": 1005, "credit_score": 750, "age": 41, "tenure": 9, "balance": 143000.0, "num_products": 3, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 99000.0, "exited": 0},
    {"customer_id": 1006, "credit_score": 500, "age": 56, "tenure": 1, "balance": 119000.0, "num_products": 1, "has_credit_card": 0, "is_active_member": 0, "estimated_salary": 43000.0, "exited": 1},
    {"customer_id": 1007, "credit_score": 640, "age": 38, "tenure": 6, "balance": 76000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 71000.0, "exited": 0},
    {"customer_id": 1008, "credit_score": 580, "age": 49, "tenure": 5, "balance": 88000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 51000.0, "exited": 1},
    {"customer_id": 1009, "credit_score": 690, "age": 31, "tenure": 7, "balance": 15000.0, "num_products": 2, "has_credit_card": 0, "is_active_member": 1, "estimated_salary": 67000.0, "exited": 0},
    {"customer_id": 1010, "credit_score": 530, "age": 47, "tenure": 2, "balance": 102000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 39000.0, "exited": 1},
    {"customer_id": 1011, "credit_score": 710, "age": 36, "tenure": 10, "balance": 64000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 93000.0, "exited": 0},
    {"customer_id": 1012, "credit_score": 605, "age": 44, "tenure": 4, "balance": 110500.0, "num_products": 1, "has_credit_card": 0, "is_active_member": 0, "estimated_salary": 48000.0, "exited": 1},
    {"customer_id": 1013, "credit_score": 770, "age": 39, "tenure": 8, "balance": 92000.0, "num_products": 3, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 108000.0, "exited": 0},
    {"customer_id": 1014, "credit_score": 560, "age": 53, "tenure": 3, "balance": 134000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 45000.0, "exited": 1},
    {"customer_id": 1015, "credit_score": 660, "age": 33, "tenure": 6, "balance": 47000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 76000.0, "exited": 0},
    {"customer_id": 1016, "credit_score": 545, "age": 58, "tenure": 2, "balance": 126000.0, "num_products": 1, "has_credit_card": 0, "is_active_member": 0, "estimated_salary": 41000.0, "exited": 1},
    {"customer_id": 1017, "credit_score": 700, "age": 40, "tenure": 7, "balance": 81000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 84000.0, "exited": 0},
    {"customer_id": 1018, "credit_score": 575, "age": 46, "tenure": 3, "balance": 97000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 50000.0, "exited": 1},
    {"customer_id": 1019, "credit_score": 735, "age": 35, "tenure": 9, "balance": 68000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 95000.0, "exited": 0},
    {"customer_id": 1020, "credit_score": 520, "age": 54, "tenure": 1, "balance": 118000.0, "num_products": 1, "has_credit_card": 0, "is_active_member": 0, "estimated_salary": 37000.0, "exited": 1},
    {"customer_id": 1021, "credit_score": 685, "age": 37, "tenure": 5, "balance": 56000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 79000.0, "exited": 0},
    {"customer_id": 1022, "credit_score": 600, "age": 50, "tenure": 4, "balance": 105000.0, "num_products": 1, "has_credit_card": 1, "is_active_member": 0, "estimated_salary": 46000.0, "exited": 1},
    {"customer_id": 1023, "credit_score": 745, "age": 32, "tenure": 8, "balance": 39000.0, "num_products": 2, "has_credit_card": 1, "is_active_member": 1, "estimated_salary": 98000.0, "exited": 0},
    {"customer_id": 1024, "credit_score": 555, "age": 57, "tenure": 2, "balance": 121500.0, "num_products": 1, "has_credit_card": 0, "is_active_member": 0, "estimated_salary": 42000.0, "exited": 1}
]

df = pd.DataFrame(customers)
sayisal = df[["credit_score", "age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member", "estimated_salary"]]
def veri_hazirlik(df, sayisal):
    df.info()
    print("Null satır kontrolü yapılıyor...")
    print(df.isnull().sum())
    if df.isnull().sum().any() != False:
        print("Null satır var.")
        print(df[df.isnull().any(axis=1)])
    print("Sayısal değerler kontrol ediliyor...")
    for column in sayisal.columns:
        if not pd.api.types.is_numeric_dtype(sayisal[column]):
            print(f"{column} sütununda sayısal olmayan değer var.")
            print(sayisal["age"])
    print("Exited kontrol ediliyor...")
    if not df["exited"].isin([0, 1]).all():
        invalid_rows = df[~df["exited"].isin([0, 1])]
        print("Yanlış Exited değerleri bulundu.")
        print(invalid_rows)
    print("Negatif değerler kontrol ediliyor...")
    inv_ages = df[df["age"] < 0]
    inv_score = df[df["credit_score"] < 0]
    inv_prdct = df[df["num_products"] < 0]
    inv_slry = df[df["estimated_salary"] < 0]
    if not inv_ages.empty:
        print("Age değeri negatif olamaz.")
        print(inv_ages)
        df = df.drop(index=inv_ages.index)
        print("Hatalı veri silindi.")
    if not inv_score.empty:
        print("Credit score değeri negatif olamaz.")
        print(inv_score)
        df = df.drop(index=inv_score.index)
        print("Hatalı veri silindi.")
    if not inv_prdct.empty:
        print("Num products değeri negatif olamaz.")
        print(inv_prdct)
        df = df.drop(index=inv_prdct.index)
        print("Hatalı veri silindi.")
    if not inv_slry.empty:
        print("Estimated salary değeri negatif olamaz.")
        print(inv_slry)
        df = df.drop(index=inv_slry.index)
        print("Hatalı veri silindi.")
    print("Diğer değerler kontol ediliyor...")
    inv_hcc = df[~df["has_credit_card"].isin([0, 1])]
    if not inv_hcc.empty:
        print("Has credit card yalnızca 0 ve 1 olabilir.")
        print(inv_hcc)
        df = df.drop(index=inv_hcc.index)
        print("Hatalı veri silindi.")
    inv_acmem = df[~df["is_active_member"].isin([0, 1])]
    if not inv_acmem.empty:
        print("Is active card yalnızca 0 ve 1 olabilir.")
        print(inv_acmem)
        df = df.drop(index=inv_acmem.index)
        print("Hatalı veri silindi.")
    print("Tüm değerler kontrol edildi.")
    return df

def veri_ozeti(df):
    mus_sayisi = len(df)
    print("Güncel müşteri sayısı:", mus_sayisi)
    ort_yas = df["age"].mean()
    print("Müşteri yaş ortalaması:", ort_yas.round(2))
    ort_bakiye = df["balance"].mean()
    print("Ortalama bakiye:", ort_bakiye.round(2))
    ort_score = df["credit_score"].mean()
    print("Ortalama kredi skoru:", ort_score.round(2))
    ayri_ort_yas = df[df["exited"] == 1]["age"].mean()
    print("Ayrılan müşterilerin yaş ortalaması:", ayri_ort_yas.round(2))
    kalan_ort_yas = df[df["exited"] == 0]["age"].mean()
    print("Kalan müşterilerin yaş ortalaması:", kalan_ort_yas.round(2))
    ayri_ort_bky = df[df["exited"] == 1]["balance"].mean()
    print("Ayrılan müşterilerin ortalama bakiyesi:" , ayri_ort_bky.round(2))
    kalan_ort_bky = df[df["exited"] == 0]["balance"].mean()
    print("Kalan müşterilerin ortalama bakiyesi:" , kalan_ort_bky.round(2))

def veri_ayir(df):
    X = df[["credit_score", "age", "tenure", "balance", "num_products", "has_credit_card", "is_active_member", "estimated_salary"]]
    y = df["exited"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify=y)
    return X_tr, X_te, y_tr, y_te

def model_egit(model, X_tr, y_tr, X_te):
    model.fit(X_tr, y_tr)
    predicts = model.predict(X_te)
    return model, predicts

def metrik_hesapla(model, predicts, y_te):
    accuracy = accuracy_score(y_te, predicts)
    recall = recall_score(y_te, predicts)
    precision = precision_score(y_te, predicts)
    f1 = f1_score(y_te, predicts)

    model_name = model.__class__.__name__

    return {
        "Model": model_name,
        "Accuracy": round(accuracy, 3),
        "Recall": round(recall, 3),
        "Precision": round(precision, 3),
        "F1 Score": round(f1, 3)
    }

df = veri_hazirlik(df, sayisal)
veri_ozeti(df)
X_tr, X_te, y_tr, y_te = veri_ayir(df)
dt_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
ada_model = AdaBoostClassifier(n_estimators=100, random_state=42)
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
modeller = [dt_model, rf_model, ada_model, gb_model]
sonuclar = []
for model in modeller:
    model, predicts = model_egit(model, X_tr, y_tr, X_te)
    sonuc = metrik_hesapla(model, predicts, y_te)
    sonuclar.append(sonuc)
sonuc_df = pd.DataFrame(sonuclar)
print("\nMODEL KARŞILAŞTIRMA TABLOSU")
print(sonuc_df.to_string(index=False))

best_model = rf_model
risk_predicts = best_model.predict(X_te)
riskli_musteriler = df.loc[X_te.index, [
    "customer_id",
    "age",
    "credit_score",
    "tenure",
    "balance",
    "num_products",
    "is_active_member",
    "estimated_salary",
    "exited"
]].copy()

riskli_musteriler["predicted_exited"] = risk_predicts
riskli_musteriler = riskli_musteriler[riskli_musteriler["predicted_exited"] == 1]

riskli_musteriler = riskli_musteriler.rename(columns={
    "exited": "actual_exited",
    "predicted_exited": "predicted_risk_class"
})

print("\nRİSKLİ MÜŞTERİLER")
print(riskli_musteriler.to_string(index=False))
    
print("-DecisionTreeClassifier: Model, ayrılan müşterilerin tamamını tespit etmiş ancak bazı müşterilerin ayrılacağını yanlış tahmin etmiş. Tek bir karar ağacıyla elde edilen sonuç diğer iki güçlü modelin gerisinde kalmış.")
print("-Random Forest Classifier: Mevcut veri setinde en başarılı modellerden biri.")
print("-AdaBoost Classifier: Decision Tree ile aynı sonuçları vermiş. Ayrılan müşterileri yakalama konusunda başarılı ancak yanlış pozitif tahminleri bulunuyor.")
print("-Gradient Boosting Classifier: Random Forest ile birlikte en başarılı sonucu veren model.")
print("En yüksek performans: Random Forest ve Gradient Boosting")
print("Bu sonuçlara göre Random Forest ve Gradient Boosting modelleri tüm değerlendirme metriklerinde %100 başarı göstermiştir. Decision Tree ve AdaBoost modelleri ise %80 doğruluk oranına ulaşmıştır.Dikkat edilmesi gereken nokta, veri setinin yalnızca 24 müşteriden oluşmasıdır. Test verisinde yaklaşık 5 müşteri bulunduğundan %100 başarı, modellerin gerçek hayatta da aynı performansı göstereceği anlamına gelmez.")
print("Random Forest ve Gradient Boosting, temel model olan Decision Tree'ye göre daha yüksek performans göstermiştir.")
print("Random Forest ve Gradient Boosting %100 Accuracy değerine ulaşmıştır.")
print("Recall değeri ise dört modelde de %100 olarak hesaplanmıştır.")
print("Random Forest ve Gradient Boosting mevcut sonuçlara göre daha başarılı modellerdir.")
print("Her iki model de tüm değerlendirme metriklerinde %100 başarı göstermiştir.")
print("Recall metriğine daha fazla önem verilmelidir.")
print("Çünkü gerçekten ayrılacak müşterilerin ne kadarının doğru tespit edildiğini gösterir.")
print("Recall değerinin yüksek olması, müşteri kaybı riskinin gözden kaçırılmasını azaltır.")
print("Bu model, bankanın müşteri ilişkileri ve müşteri tutundurma ekiplerinde kullanılabilir.")
print("Ayrılma riski yüksek müşteriler önceden belirlenerek bu müşterilere özel kampanyalar,")
print("indirimler veya kişiselleştirilmiş teklifler sunulabilir.")
print("Yanlış pozitif: Model, aslında bankadan ayrılmayacak bir müşteriyi ayrılacak olarak tahmin eder.")
print("Bu durumda banka gereksiz kampanya ve indirim maliyetlerine katlanabilir.")
print("Yanlış negatif: Model, aslında bankadan ayrılacak bir müşteriyi ayrılmayacak olarak tahmin eder.")
print("Bu durumda banka müşteriyi elde tutmak için önlem alamaz ve müşteri kaybı yaşayabilir.")
print("Banka açısından yanlış negatif sonuçlar daha büyük gelir kaybına yol açabileceğinden,")
print("ayrılma riski taşıyan müşterileri kaçırmamak için Recall metriği önemlidir.")

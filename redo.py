import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
pd.set_option('display.max_columns', None)


#достали датасет
file_path = "dataset.xlsx"
df = pd.read_excel(
    file_path,
    names=['name', 'desc'],
    skiprows=2
)

df['desc'] = df['desc'].fillna("").astype(str)


#совеместили в одну колонку
df['text'] = (
    df["name"].str.strip()
    + " "
    + df["desc"].str.strip()
)
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True)


#достаем метки
BETHESDA_PATTERN = re.compile(
    r'(?:'
    r'Bethesda[^.]{0,100}?'
    r'|диагностическ[^.]{0,100}?'
    r')'
    r'\b(I{1,3}|IV|V)\b',
    flags=re.IGNORECASE
)

def extract_bethesda_labels(text: str):
    if not isinstance(text, str):
        return []

    matches = BETHESDA_PATTERN.findall(text)

    # нормализуем (I, II, III, IV, V)
    labels = [m.upper() for m in matches]

    return labels

df["bethesda_all"] = df["text"].apply(extract_bethesda_labels)


#надо оставить одну метку (максимальную)
BETHESDA_ORDER = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5}

def choose_single_label(labels):
    if not labels:
        return None
    return max(labels, key=lambda x: BETHESDA_ORDER.get(x, 0))

df["bethesda"] = df["bethesda_all"].apply(choose_single_label)


#убрал строки без метки
df_labeled = df[df["bethesda"].notna()].copy()


#закодировал метки
df_labeled["bethesda_num"] = df_labeled["bethesda"].map(BETHESDA_ORDER)


#baseline embeddings
X_text = df_labeled["text"]
y = df_labeled["bethesda_num"]

X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    max_features=20000,
    min_df=3
)

X_train = tfidf.fit_transform(X_train_text)
X_test = tfidf.transform(X_test_text)


#классификатор
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

#тестирование
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred, digits=3))



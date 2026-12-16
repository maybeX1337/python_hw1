import pandas as pd
import numpy as np
import scipy.stats as sp

data = pd.read_csv("/Users/daniil_semyanuk/dirty_customers-selected-columns.csv")

data = data.drop(columns=["unused_flag"])
bad_tokens = ["", "nan", "none", "null", "n/a", "na", "-", "—", "?"]


for i in data.columns:
    mask = data[i].astype(str).str.strip().str.lower().isin(bad_tokens)
    data.loc[mask, i] = np.nan
    data[i] = data[i].ffill()
    #print(f"{i}: {mask.sum()}")

for i in data.columns:
    mask = data[i].astype(str).str.strip().str.lower().isin(bad_tokens)
    print(f"{i}: {mask.sum()}")
#print(data.isnull().sum())


dublic = data.duplicated(subset=["customer_id"]).sum()
data = data.drop_duplicates(subset=["customer_id"], keep="first").reset_index(drop=True)

dublic1 = data.duplicated(subset=["customer_id"]).sum()

print(f"Дубликаты: {dublic}")
print(f"Дубликаты после удаления: {dublic1}")



for col in data.select_dtypes(include="object").columns:
    data[col] = data[col].astype(str).str.strip()

data["full_name"] = data["full_name"].str.title()
data["account_status"] = data["account_status"].str.title()

country_map = {
    "usa": "USA",
    "u.s.a.": "USA",
    "united states": "USA",
    "uk": "UK",
    "united kingdom": "UK",
}
data["country"] = data["country"].str.lower().replace(country_map).str.upper()

short_surnames = data[data["full_name"].str.split().str[-1].str.len() <= 4]

print(data["account_status"].value_counts())
print(data["country"].value_counts())
print(data["full_name"].head(10))
print(short_surnames["full_name"].unique())


data["full_name"] = data["full_name"].str.replace(r"\s+", " ", regex=True)

names = data["full_name"].unique()
for i in names:
    for j in names:
        if i == j[:-1]:
            data["full_name"] = data["full_name"].replace(i, j)

mask = data["email"].str.fullmatch(r"[^@\s]+@[^@\s]+\.[a-zA-Z]+")
data.loc[~mask, "email"] = np.nan


data["age"] = pd.to_numeric(data["age"], errors="coerce")
mask = (data["age"] < 0) | (data["age"] > 120)
data.loc[mask, "age"] = np.nan

data["order_amount"] = pd.to_numeric(data["order_amount"], errors="coerce")
mask = (data["order_amount"] < 0) | (data["order_amount"] == 1000000)
data.loc[mask, "order_amount"] = np.nan


mask = data["signup_date"].str.match(r"^\d{2}-")
data.loc[mask, "signup_date"] = pd.to_datetime(data.loc[mask, "signup_date"], format="%d-%m-%Y").dt.strftime("%Y-%m-%d")
data["signup_date"] = pd.to_datetime(data["signup_date"], format="mixed", errors="coerce")



data["notes"] = data["notes"].str.replace("ReciÃ©ved", "Received")
data["notes"] = data["notes"].replace("urgent", "urgent escalation")
mask = data["notes"].str.lower().str.contains("lorem ipsum|test|sample|�")
data.loc[mask, "notes"] = np.nan

for i in ["age", "order_amount"]:
    x = data[i].dropna()
    print(i)

    # Меры центральной тенденции
    print("Среднее:", x.mean())
    print("Медиана:", x.median())
    print("Мода:", x.mode().tolist())

    # Меры разброса
    print("Размах:", x.max() - x.min())
    print("Дисперсия:", x.var())
    print("Стандартное отклонение:", x.std())
    print("Межквартильный размах:", x.quantile(0.75) - x.quantile(0.25))
    print("Коэффициент вариации:", x.std() / x.mean() * 100)

    # Меры формы
    print("Асимметрия:", sp.skew(x))
    print("Эксцесс:", sp.kurtosis(x))

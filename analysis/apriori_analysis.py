import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules


# ============================================================
# 1. LOAD & NORMALISASI KOLOM
# ============================================================

def load_data(path):
    """
    Load dataset Online Retail dari Excel
    serta normalisasi nama kolom menjadi lowercase + underscore.
    """
    df = pd.read_excel(path, engine="openpyxl")

    # Normalisasi nama kolom
    df.columns = (
        df.columns.str.strip()
                  .str.lower()
                  .str.replace(" ", "_")
    )
    return df


# ============================================================
# 2. CLEANING DASAR
# ============================================================

def basic_clean(df):
    """
    Cleaning dataset:
    - buang quantity <= 0
    - hitung totalprice = quantity * price
    - drop customer_id yang kosong
    - convert tanggal
    """
    # Buang quantity negatif/0
    if "quantity" in df.columns:
        df = df[df["quantity"] > 0]
    else:
        raise KeyError("Kolom 'quantity' tidak ditemukan.")

    # Hitung totalprice
    if "price" in df.columns:
        df.loc[:, "totalprice"] = df["quantity"] * df["price"]

    else:
        raise KeyError("Kolom 'price' tidak ditemukan.")

    # Drop customer tanpa ID
    if "customer_id" in df.columns:
        df = df.dropna(subset=["customer_id"])
    else:
        raise KeyError("Kolom 'customer_id' tidak ditemukan.")

    # Convert InvoiceDate
    if "invoicedate" in df.columns:
        df["invoicedate"] = pd.to_datetime(df["invoicedate"], errors="coerce")

    return df


# ============================================================
# 3. PERSIAPAN DATA BASKET (INVOICE × PRODUCT)
# ============================================================

def prepare_basket(df, country_filter="United Kingdom", min_item_freq=20):
    """
    Membuat basket matrix untuk Apriori:
    invoice × description (one-hot encoded).
    
    Parameter:
      - country_filter: hanya ambil transaksi dari negara tertentu
      - min_item_freq : ambil hanya item yang sering muncul (untuk kurangi RAM & noise)
    """

    # Filter negara
    df_country = df[df["country"] == country_filter].copy()

    # Ambil item dengan frekuensi minimal (opsional agar hemat RAM)
    item_counts = df_country["description"].value_counts()
    frequent_items = item_counts[item_counts >= min_item_freq].index

    df_country = df_country[df_country["description"].isin(frequent_items)].copy()

    # Pivot → basket matrix
    basket = (df_country
              .groupby(["invoice", "description"])["quantity"]
              .sum()
              .unstack()
              .fillna(0)
              .astype(int))

    # Convert quantity → 1/0 untuk Apriori
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)

    return basket


# ============================================================
# 4. FREQUENT ITEMSETS
# ============================================================

def generate_frequent_itemsets(basket, min_support=0.02):
    """
    Menghasilkan frequent itemsets dengan Apriori.
    """
    frequent_itemsets = apriori(
        basket,
        min_support=min_support,
        use_colnames=True
    )
    frequent_itemsets = frequent_itemsets.sort_values("support", ascending=False)
    return frequent_itemsets


# ============================================================
# 5. ASSOCIATION RULES
# ============================================================

def generate_rules(frequent_itemsets, metric="confidence", min_threshold=0.3):
    """
    Build association rules (support, confidence, lift).
    """
    rules = association_rules(
        frequent_itemsets,
        metric=metric,
        min_threshold=min_threshold
    )

    # Convert frozenset → string (agar mudah dibaca)
    rules["antecedents_str"] = rules["antecedents"].apply(lambda x: ", ".join(list(x)))
    rules["consequents_str"] = rules["consequents"].apply(lambda x: ", ".join(list(x)))

    rules = rules.sort_values(["lift", "confidence"], ascending=False)
    return rules


# ============================================================
# 6. PIPELINE LENGKAP APRIORI
# ============================================================

def apriori_pipeline(path,
                     country="United Kingdom",
                     min_item_freq=20,
                     min_support=0.02,
                     min_confidence=0.3):

    df = load_data(path)
    df = basic_clean(df)

    basket = prepare_basket(df,
                            country_filter=country,
                            min_item_freq=min_item_freq)

    freq_items = generate_frequent_itemsets(basket,
                                            min_support=min_support)

    rules = generate_rules(freq_items,
                           metric="confidence",
                           min_threshold=min_confidence)

    return df, basket, freq_items, rules


if __name__ == "__main__":
    path = "data/online_retail.xlsx"

    print("Menjalankan Apriori Pipeline...\n")
    df, basket, freq, rules = apriori_pipeline(path)

    print("Frequent Itemsets:")
    print(freq.head())

    print("\nTop 10 Rules:")
    print(rules[["antecedents_str", "consequents_str", "support", "confidence", "lift"]].head(10))

import pandas as pd
from datetime import timedelta


# ============================================================
# 1. RFM CORE CALCULATION
# ============================================================

def calculate_rfm(df):
    """
    Menghitung Recency, Frequency, Monetary untuk setiap customer_id.
    """

    # Tentukan snapshot date
    snapshot_date = df["invoicedate"].max() + timedelta(days=1)

    # Group by customer
    rfm = df.groupby("customer_id").agg({
        "invoicedate": lambda x: (snapshot_date - x.max()).days,  # Recency
        "invoice": "nunique",                                    # Frequency
        "totalprice": "sum"                                      # Monetary
    })

    rfm.columns = ["recency", "frequency", "monetary"]

    # Pastikan tidak ada monetary <= 0
    rfm = rfm[rfm["monetary"] > 0]

    return rfm


# ============================================================
# 2. RFM SCORING (1–4)
# ============================================================

def safe_qcut(series, q=4, ascending=True):
    """
    Membuat qcut yang aman:
    - Menangani duplicates
    - Melakukan fallback ke rank-based quantile jika bin tidak cukup
    """

    try:
        bins = pd.qcut(series, q=q, duplicates="drop")
        n_bins = bins.cat.categories.size
    except ValueError:
        # Jika total value terlalu sedikit → fallback rank scaling
        return pd.qcut(series.rank(method="first"), q=q, labels=False) + 1

    # Buat label adaptif (jumlahnya sesuai jumlah bins)
    if ascending:
        labels = list(range(1, n_bins + 1))
    else:
        labels = list(range(n_bins, 0, -1))

    return pd.qcut(series, q=n_bins, labels=labels, duplicates="drop").astype(int)



def rfm_scoring(rfm):
    """
    RFM scoring dinamis + aman untuk dataset skewed.
    """

    # Recency (lower is better → descending labels)
    rfm["r_score"] = safe_qcut(rfm["recency"], q=4, ascending=False)

    # Frequency (higher is better)
    rfm["f_score"] = safe_qcut(rfm["frequency"], q=4, ascending=True)

    # Monetary (higher is better)
    rfm["m_score"] = safe_qcut(rfm["monetary"], q=4, ascending=True)

    # RFM SUM
    rfm["rfm_sum"] = (
        rfm["r_score"] + rfm["f_score"] + rfm["m_score"]
    )

    # RFM STRING
    rfm["rfm_string"] = (
        rfm["r_score"].astype(str)
        + rfm["f_score"].astype(str)
        + rfm["m_score"].astype(str)
    )

    return rfm


# ============================================================
# 3. BASIC SEGMENTATION BERDASARKAN TOTAL SCORE
# ============================================================

def segment_rfm(rfm):
    """
    Mengkategorikan customer berdasarkan skor total.
    """
    segment = []
    for score in rfm["rfm_sum"]:
        if score >= 10:
            segment.append("VIP")
        elif score >= 8:
            segment.append("Loyal Customer")
        elif score >= 6:
            segment.append("Potential Loyalist")
        else:
            segment.append("At Risk / Needs Attention")

    rfm["segment"] = segment
    return rfm




# ============================================================
# 5. FULL PIPELINE
# ============================================================

def rfm_pipeline(df):
    """
    Pipeline lengkap RFM:
    - calculate rfm
    - scoring
    - segmentation
    """

    rfm = calculate_rfm(df)
    rfm = rfm_scoring(rfm)
    rfm = segment_rfm(rfm)

    return rfm

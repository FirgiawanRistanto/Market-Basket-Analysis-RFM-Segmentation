from analysis.apriori_analysis import apriori_pipeline
from analysis.rfm_analysis import rfm_pipeline
from visualization import (
    plot_support_distribution,
    plot_rules_scatter,
    plot_rules_lift,
    plot_rfm_distributions,
    plot_rfm_segments_bar,
    plot_rfm_scatter,
    plot_kmeans_clusters
)

# ============================================
# Path dataset
# ============================================
path = "data/online_retail.xlsx"


# ============================================
# 1. APRIORI ANALYSIS
# ============================================

print("\n=== Menjalankan Apriori Pipeline ===")
df, basket, freq_items, rules = apriori_pipeline(path)

print("\n=== Top 10 Association Rules ===")
print(
    rules[
        ["antecedents_str", "consequents_str", "support", "confidence", "lift"]
    ].head(10)
)

print("\n=== Menampilkan Visualisasi Apriori ===")
plot_support_distribution(freq_items)
plot_rules_scatter(rules)
plot_rules_lift(rules)


# ============================================
# 2. RFM ANALYSIS
# ============================================

print("\n=== Menghitung RFM ===")
rfm = rfm_pipeline(df)  # tanpa KMeans

print("\n=== Sample RFM Data ===")
print(rfm.head())

print("\n=== Menampilkan Visualisasi RFM ===")
plot_rfm_distributions(rfm)
plot_rfm_segments_bar(rfm)
plot_rfm_scatter(rfm)


# ============================================
# 3. OPTIONAL: KMEANS CLUSTERING (aktifkan bila diperlukan)
# ============================================

# Jika ingin menjalankan clustering:
print("\n=== Menjalankan KMeans Clustering ===")
rfm, model = rfm_pipeline(df, use_kmeans=True, k=4)
plot_kmeans_clusters(rfm)

print("\n=== Analisis selesai. ===")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# ======================================================================
# 1. VISUALISASI APRIORI
# ======================================================================

def plot_support_distribution(frequent_itemsets, top_n=20):
    """
    Menampilkan 20 itemset dengan support tertinggi.
    """
    plt.figure(figsize=(10,6))
    top_support = frequent_itemsets.head(top_n)

    sns.barplot(x="support", 
                y=top_support["itemsets"].apply(lambda x: ', '.join(list(x))),
                data=top_support,
                palette="viridis")

    plt.title(f"Top {top_n} Frequent Itemsets by Support")
    plt.xlabel("Support")
    plt.ylabel("Itemsets")
    plt.tight_layout()
    plt.show()



def plot_rules_scatter(rules):
    """
    Scatter plot support vs confidence untuk melihat distribusi rules.
    """
    plt.figure(figsize=(8,6))
    plt.scatter(rules["support"], rules["confidence"], alpha=0.6)
    plt.xlabel("Support")
    plt.ylabel("Confidence")
    plt.title("Support vs Confidence")
    plt.grid(True)
    plt.tight_layout()
    plt.show()



def plot_rules_lift(rules, top_n=15):
    """
    Menampilkan aturan dengan lift tertinggi.
    """
    top_rules = rules.head(top_n)
    
    plt.figure(figsize=(10,6))
    sns.barplot(
        x="lift",
        y=top_rules["antecedents_str"] + " → " + top_rules["consequents_str"],
        data=top_rules,
        palette="inferno"
    )
    plt.title(f"Top {top_n} Rules by Lift")
    plt.xlabel("Lift")
    plt.ylabel("Rule")
    plt.tight_layout()
    plt.show()



# ======================================================================
# 2. VISUALISASI RFM
# ======================================================================

def plot_rfm_distributions(rfm):
    """
    Plot distribusi Recency, Frequency, dan Monetary.
    """
    plt.figure(figsize=(16,4))

    plt.subplot(1,3,1)
    sns.histplot(rfm["recency"], bins=30, kde=True, color="blue")
    plt.title("Recency Distribution")

    plt.subplot(1,3,2)
    sns.histplot(rfm["frequency"], bins=30, kde=True, color="green")
    plt.title("Frequency Distribution")

    plt.subplot(1,3,3)
    sns.histplot(rfm["monetary"], bins=30, kde=True, color="red")
    plt.title("Monetary Distribution")

    plt.tight_layout()
    plt.show()



def plot_rfm_segments_bar(rfm):
    """
    Menampilkan jumlah customer per segment.
    """
    plt.figure(figsize=(8,5))
    sns.countplot(x="segment", data=rfm, palette="coolwarm")
    plt.title("Customer Count per RFM Segment")
    plt.xlabel("Segment")
    plt.ylabel("Count")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()



def plot_rfm_scatter(rfm):
    """
    Scatter recency vs monetary dengan warna berdasarkan segment.
    """
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x="recency",
        y="monetary",
        hue="segment",
        data=rfm,
        palette="turbo",
        alpha=0.7
    )
    plt.title("Recency vs Monetary by Segment")
    plt.tight_layout()
    plt.show()




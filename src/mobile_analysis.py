from __future__ import annotations

import pandas as pd
import numpy as np
from .common import ROOT, numeric, save_table, plot_bar, minmax, percentile, parse_capacity


def run_mobile_analysis() -> tuple[dict[str, pd.DataFrame], list[str]]:
    path = ROOT / "data" / "raw" / "mobile_sales_dataset.csv"
    if not path.exists():
        raise FileNotFoundError("Mobile dataset not found. Run: python download_mobile_dataset.py")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    aliases = {c.lower().replace(" ", "").replace("_", ""): c for c in df.columns}
    def find(*names):
        for n in names:
            key = n.lower().replace(" ", "").replace("_", "")
            if key in aliases:
                return aliases[key]
        return None
    colmap = {
        "Brand": find("Brand", "Company"), "Model": find("Model", "Product Name"),
        "Memory": find("Memory", "RAM"), "Storage": find("Storage", "ROM"),
        "Rating": find("Rating", "Ratings"), "Selling Price": find("Selling Price", "Sale Price", "Price"),
        "Original Price": find("Original Price", "Mrp", "List Price")
    }
    missing = [k for k, v in colmap.items() if v is None]
    if missing:
        raise ValueError(f"Mobile data is missing required columns: {missing}. Available: {list(df.columns)}")
    df = df.rename(columns={v: k for k, v in colmap.items()})
    df["Brand"] = df["Brand"].astype(str).str.strip()
    df["Model"] = df["Model"].astype(str).str.strip()
    df["Memory"] = df["Memory"].fillna("").astype(str).str.strip()
    df["Storage"] = df["Storage"].fillna("").astype(str).str.strip()
    df = numeric(df, ["Rating", "Selling Price", "Original Price"])
    # In this source, rating 0 is used as a missing/unrated placeholder.
    df.loc[(df["Rating"] <= 0) | (df["Rating"] > 5), "Rating"] = np.nan
    df["Memory_GB"] = parse_capacity(df["Memory"])
    df["Storage_GB"] = parse_capacity(df["Storage"])
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=["Brand", "Model", "Selling Price"])
    df = df[(df["Selling Price"] > 0) & (df["Brand"].str.lower() != "nan")]
    df["discount_amount"] = (df["Original Price"] - df["Selling Price"]).clip(lower=0)
    df["discount_pct"] = np.where(df["Original Price"] > 0, df["discount_amount"] / df["Original Price"] * 100, np.nan)

    # Collapse color duplicates to a model + RAM + storage listing variant.
    variant = df.groupby(["Brand", "Model", "Memory", "Storage", "Memory_GB", "Storage_GB"], dropna=False, as_index=False).agg(
        selling_price=("Selling Price", "mean"), original_price=("Original Price", "mean"),
        rating=("Rating", "mean"), discount_amount=("discount_amount", "mean"), discount_pct=("discount_pct", "mean"), listings=("Model", "size")
    )
    results: dict[str, pd.DataFrame] = {}

    # Q1: count distinct models, not colors/configuration rows.
    brand_count = df.groupby("Brand", as_index=False).agg(model_count=("Model", "nunique"), listing_count=("Model", "size")).sort_values("model_count", ascending=False)
    results["Q1 Mobile brands with the most distinct models"] = save_table(brand_count, "mobile", "q01_brand_model_counts.csv")

    # Q2: top model variants by mean selling price.
    top_price = variant.sort_values("selling_price", ascending=False).head(10)
    results["Q2 Top 10 mobile models by selling price"] = save_table(top_price, "mobile", "q02_top10_selling_price.csv")

    # Q3: brand average selling price.
    brand_price = variant.groupby("Brand", as_index=False).agg(average_selling_price=("selling_price", "mean"), products=("Model", "nunique")).sort_values("average_selling_price", ascending=False)
    results["Q3 Average selling price by brand"] = save_table(brand_price, "mobile", "q03_average_selling_price_by_brand.csv")
    plot_bar(brand_price, "Brand", "average_selling_price", "Average mobile selling price by brand", "mobile_avg_price_by_brand.png", top_n=15)

    # Q4: average discount percentage by brand.
    brand_discount = variant.groupby("Brand", as_index=False).agg(average_discount_pct=("discount_pct", "mean"), average_discount_amount=("discount_amount", "mean"), products=("Model", "nunique")).sort_values("average_discount_pct", ascending=False)
    results["Q4 Average discount by brand"] = save_table(brand_discount, "mobile", "q04_average_discount_by_brand.csv")

    # Q5: rating and price comparison, show sample size to avoid tiny groups being misleading.
    brand_ratings = variant.groupby("Brand", as_index=False).agg(average_rating=("rating", "mean"), average_selling_price=("selling_price", "mean"), products=("Model", "nunique"))
    brand_ratings = brand_ratings.sort_values(["average_rating", "products"], ascending=[False, False])
    results["Q5 Highest average brand ratings and price"] = save_table(brand_ratings, "mobile", "q05_brand_ratings_and_price.csv")

    # Q6: average price across numeric storage capacities.
    storage_price = variant.dropna(subset=["Storage_GB"]).groupby("Storage_GB", as_index=False).agg(
        average_selling_price=("selling_price", "mean"), median_selling_price=("selling_price", "median"), models=("Model", "nunique")
    ).sort_values("Storage_GB")
    results["Q6 Storage capacity versus selling price"] = save_table(storage_price, "mobile", "q06_storage_vs_price.csv")

    # Q7: models with greatest discount amount.
    biggest_discount = variant.sort_values(["discount_amount", "discount_pct"], ascending=False).head(10)
    results["Q7 Top discount amounts and percentages"] = save_table(biggest_discount, "mobile", "q07_top_discount_models.csv")

    # Q8: rating/price balance by RAM + storage configuration.
    config = variant.dropna(subset=["Memory_GB", "Storage_GB"]).groupby(["Memory", "Storage", "Memory_GB", "Storage_GB"], dropna=False, as_index=False).agg(
        average_selling_price=("selling_price", "mean"), average_rating=("rating", "mean"), products=("Model", "nunique")
    )
    config["rating_score"] = percentile(config["average_rating"]) * 100
    config["price_score"] = percentile(config["average_selling_price"], higher_is_better=False) * 100
    config["balance_score"] = config["rating_score"] * 0.5 + config["price_score"] * 0.5
    config = config.sort_values("balance_score", ascending=False)
    results["Q8 Best balance of memory, storage, price and rating"] = save_table(config, "mobile", "q08_memory_storage_balance.csv")

    # Q9: value-for-money score; five equal-weight normalized components.
    value = variant.copy()
    value["rating_component"] = minmax(value["rating"]).where(value["rating"].notna(), 0) * 100
    value["discount_component"] = minmax(value["discount_pct"]).where(value["discount_pct"].notna(), 0) * 100
    value["storage_component"] = minmax(value["Storage_GB"]).where(value["Storage_GB"].notna(), 0) * 100
    value["memory_component"] = minmax(value["Memory_GB"]).where(value["Memory_GB"].notna(), 0) * 100
    value["price_component"] = minmax(value["selling_price"], higher_is_better=False) * 100
    components = ["rating_component", "discount_component", "storage_component", "memory_component", "price_component"]
    value["value_score"] = value[components].mean(axis=1)
    value = value.sort_values("value_score", ascending=False)
    results["Q9 Top 10 best value for money models"] = save_table(value.head(10), "mobile", "q09_best_value_top10.csv")

    # Q10: the dataset has no observed Good Product label. Create a documented heuristic target.
    rating_cut = variant["rating"].median()
    price_cut = variant["selling_price"].median()
    variant["Good_Product"] = ((variant["rating"] >= rating_cut) & (variant["selling_price"] <= price_cut)).astype(int)
    corr_cols = ["Good_Product", "rating", "selling_price", "discount_pct", "Memory_GB", "Storage_GB", "discount_amount"]
    corr = variant[corr_cols].corr(numeric_only=True)[["Good_Product"]].drop(index="Good_Product").reset_index().rename(columns={"index": "factor", "Good_Product": "correlation_with_good_product"})
    corr["absolute_correlation"] = corr["correlation_with_good_product"].abs()
    corr = corr.sort_values("absolute_correlation", ascending=False)
    results["Q10 Factors associated with the heuristic Good Product label"] = save_table(corr, "mobile", "q10_good_product_factor_correlations.csv")
    results["Q10 Label definition and threshold"] = save_table(pd.DataFrame([{
        "label": "Good_Product", "rule": "average rating >= dataset median AND average selling price <= dataset median",
        "median_rating_threshold": rating_cut, "median_selling_price_threshold": price_cut,
        "good_product_count": int(variant["Good_Product"].sum()), "variant_count": len(variant)
    }]), "mobile", "q10_good_product_definition.csv")

    plot_bar(brand_count, "Brand", "model_count", "Distinct mobile models by brand", "mobile_brand_model_counts.png", top_n=15)
    plot_bar(storage_price, "Storage_GB", "average_selling_price", "Average selling price by storage capacity", "mobile_storage_price.png", horizontal=False)

    notes = [
        "The public dataset uses Flipkart mobile listings and has Brand, Model, Memory, Storage, Rating, Selling Price and Original Price fields.",
        "Duplicate colour listings are collapsed to Brand + Model + Memory + Storage variants using mean price/rating; Q1 counts distinct model names per brand. Ratings of 0 are treated as unrated.",
        "Memory and storage values are converted to GB (1 TB = 1024 GB; 1024 MB = 1 GB). Q8 excludes variants without a parseable RAM or storage value.",
        "Discount amount = max(Original Price - Selling Price, 0); discount percentage = discount amount / Original Price × 100. Missing original prices remain missing for discount calculations.",
        "Q8 balance score weights rating percentile and inverse selling-price percentile equally (50% each). Q9 value score equally weights rating, discount percentage, storage, RAM and inverse selling price after min-max normalization; missing rating/discount/specification values receive zero credit for that component.",
        "The source dataset does not contain a Good Product target column. Q10 creates an exploratory proxy: rating >= median rating AND selling price <= median selling price. Its correlations are therefore partly circular and must not be interpreted as independent predictive evidence.",
    ]
    return results, notes

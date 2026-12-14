"""Generate a reproducible synthetic e-commerce dataset for DataAI."""

from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_FILE = OUTPUT_DIR / "sales_data.csv"

NUM_ROWS = 10_000
RANDOM_SEED = 42


PRODUCTS = {
    "Laptop": ("Electronics", 999.99),
    "Smartphone": ("Electronics", 699.99),
    "Tablet": ("Electronics", 449.99),
    "Headphones": ("Electronics", 149.99),
    "Monitor": ("Electronics", 299.99),
    "Keyboard": ("Accessories", 79.99),
    "Mouse": ("Accessories", 39.99),
    "USB-C Hub": ("Accessories", 59.99),
    "Webcam": ("Accessories", 89.99),
    "Office Chair": ("Furniture", 249.99),
    "Standing Desk": ("Furniture", 499.99),
    "Desk Lamp": ("Furniture", 49.99),
    "Backpack": ("Lifestyle", 69.99),
    "Water Bottle": ("Lifestyle", 24.99),
    "Smartwatch": ("Wearables", 199.99),
    "Fitness Tracker": ("Wearables", 99.99),
}


REGIONS = [
    "Germany",
    "France",
    "Italy",
    "Spain",
    "Netherlands",
    "Austria",
    "Belgium",
    "Portugal",
]

REGION_WEIGHTS = [
    0.25,
    0.18,
    0.15,
    0.13,
    0.10,
    0.08,
    0.06,
    0.05,
]


def generate_sales_data() -> pd.DataFrame:
    """Generate synthetic transaction records."""

    rng = np.random.default_rng(RANDOM_SEED)

    # Generate dates with increased holiday sales activity.
    dates = pd.date_range(
        start="2024-01-01",
        end="2025-12-31",
        freq="D",
    )

    date_weights = np.ones(len(dates))
    date_weights[dates.month == 11] = 1.8
    date_weights[dates.month == 12] = 2.2
    date_weights[dates.month == 1] = 0.8
    date_weights /= date_weights.sum()

    order_dates = rng.choice(
        dates.to_numpy(),
        size=NUM_ROWS,
        p=date_weights,
    )

    # Select products and their associated attributes.
    products = rng.choice(
        list(PRODUCTS),
        size=NUM_ROWS,
    )

    categories = [
        PRODUCTS[product][0]
        for product in products
    ]

    unit_prices = np.array([
        PRODUCTS[product][1]
        for product in products
    ])

    # Generate geographical distribution.
    regions = rng.choice(
        REGIONS,
        size=NUM_ROWS,
        p=REGION_WEIGHTS,
    )

    # Generate regular order quantities.
    quantities = rng.integers(
        1,
        8,
        size=NUM_ROWS,
    )

    # Introduce unusual bulk purchases.
    anomaly_indices = rng.choice(
        NUM_ROWS,
        size=50,
        replace=False,
    )

    quantities[anomaly_indices] = rng.integers(
        30,
        100,
        size=len(anomaly_indices),
    )

    # Generate percentage discounts.
    discounts = rng.choice(
        [0, 5, 10, 15, 20, 25],
        size=NUM_ROWS,
        p=[0.35, 0.20, 0.20, 0.12, 0.08, 0.05],
    )

    # Calculate financial metrics in euros.
    gross_sales = quantities * unit_prices

    revenue = np.round(
        gross_sales * (1 - discounts / 100),
        2,
    )

    cost_ratios = rng.uniform(
        0.45,
        0.80,
        size=NUM_ROWS,
    )

    costs = np.round(
        gross_sales * cost_ratios,
        2,
    )

    profit = np.round(
        revenue - costs,
        2,
    )

    # Generate customer ratings.
    ratings = np.round(
        np.clip(
            rng.normal(4.1, 0.7, size=NUM_ROWS),
            1.0,
            5.0,
        ),
        1,
    )

    # Introduce exactly 500 missing ratings.
    missing_indices = rng.choice(
        NUM_ROWS,
        size=500,
        replace=False,
    )

    ratings[missing_indices] = np.nan

    # Assemble the dataset.
    df = pd.DataFrame({
        "order_date": pd.to_datetime(order_dates),
        "product": products,
        "category": categories,
        "region": regions,
        "quantity": quantities,
        "unit_price": unit_prices,
        "revenue": revenue,
        "cost": costs,
        "profit": profit,
        "discount": discounts,
        "customer_rating": ratings,
    })

    df = df.sort_values(
        "order_date",
        kind="stable",
    ).reset_index(drop=True)

    df.insert(
        0,
        "order_id",
        [f"ORD-{i:06d}" for i in range(1, NUM_ROWS + 1)],
    )

    return df


def main() -> None:
    """Generate and save the example dataset."""

    df = generate_sales_data()

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        date_format="%Y-%m-%d",
        encoding="utf-8",
    )

    print("\n--- DataAI Sample Dataset ---")
    print(f"File: {OUTPUT_FILE.name}")
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Products: {df['product'].nunique()}")
    print(f"Regions: {df['region'].nunique()}")
    print(f"Missing values: {df.isna().sum().sum()}")
    print(f"Bulk orders: {(df['quantity'] >= 30).sum()}")
    print(f"Total revenue: €{df['revenue'].sum():,.2f}")
    print(f"Total profit: €{df['profit'].sum():,.2f}")
    print(f"File size: {OUTPUT_FILE.stat().st_size / 1024:.2f} KB")
    print("\nDataset generated successfully.")


if __name__ == "__main__":
    main()
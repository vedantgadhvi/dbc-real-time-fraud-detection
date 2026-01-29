# Databricks notebook source
# MAGIC %md
# MAGIC # 01 - Data Generation for Fraud Detection System
# MAGIC
# MAGIC This notebook generates realistic synthetic banking transaction data

# COMMAND ----------

from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
import random
import builtins
from datetime import datetime, timedelta

# COMMAND ----------

# MAGIC %md
# MAGIC ## Configuration

# COMMAND ----------

# Number of records to generate
NUM_CUSTOMERS = 1000
NUM_TRANSACTIONS = 50000
NUM_MERCHANTS = 200

# Set seed for reproducibility
random.seed(42)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Generate Merchants (High Risk & Normal)

# COMMAND ----------

# Define merchant categories with risk levels
merchant_categories = [
    # Low Risk (0-30)
    ("Grocery", "low", 10),
    ("Gas Station", "low", 15),
    ("Pharmacy", "low", 12),
    ("Restaurant", "low", 20),
    ("Utilities", "low", 8),
    
    # Medium Risk (31-60)
    ("Electronics", "medium", 45),
    ("Jewelry", "medium", 50),
    ("Travel", "medium", 40),
    ("Hotel", "medium", 35),
    ("Clothing", "medium", 30),
    
    # High Risk (61-100)
    ("Crypto Exchange", "high", 85),
    ("Online Casino", "high", 90),
    ("Offshore Merchant", "high", 95),
    ("Gift Cards", "high", 70),
    ("Wire Transfer", "high", 80),
]

merchants_data = []
merchant_id = 1

for category, risk_level, risk_score in merchant_categories:
    # Create multiple merchants per category
    num_per_category = NUM_MERCHANTS // len(merchant_categories)
    for i in range(num_per_category):
        merchants_data.append({
            "merchant_id": f"M{merchant_id:05d}",
            "merchant_name": f"{category} #{i+1}",
            "category": category,
            "risk_level": risk_level,
            "risk_score": risk_score + random.randint(-5, 5),
            "country": random.choice(["US", "US", "US", "US", "UK", "CA", "MX", "DE", "CN"])
        })
        merchant_id += 1

merchants_df = spark.createDataFrame(merchants_data)

# Save to Delta table
merchants_df.write.format("delta").mode("overwrite").saveAsTable("merchants")

display(merchants_df.groupBy("risk_level").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Generate Customer Profiles

# COMMAND ----------

countries = ["US"] * 85 + ["UK"] * 5 + ["CA"] * 5 + ["DE"] * 3 + ["AU"] * 2

customers_data = []
for i in range(1, NUM_CUSTOMERS + 1):
    # Create realistic customer profiles
    avg_amount = random.choice([50, 75, 100, 150, 200, 500, 1000, 2000])
    
    customers_data.append({
        "customer_id": f"C{i:06d}",
        "customer_name": f"Customer {i}",
        "home_country": random.choice(countries),
        "avg_transaction_amount": avg_amount,
        "max_transaction_amount": avg_amount * random.uniform(3, 8),
        "account_age_days": random.randint(30, 3650),
        "total_transactions": random.randint(10, 500),
        "fraud_history": random.choice([0] * 95 + [1] * 5),  # 5% have fraud history
        "risk_tolerance": random.choice(["low", "medium", "high"])
    })

customers_df = spark.createDataFrame(customers_data)
customers_df.write.format("delta").mode("overwrite").saveAsTable("customer_profiles")

display(customers_df.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Generate Transactions (Mix of Normal + Fraud)

# COMMAND ----------

# Get customers and merchants for joins
customers = spark.table("customer_profiles").collect()
merchants = spark.table("merchants").collect()

# Generate transactions
transactions_data = []
base_time = datetime.now() - timedelta(days=30)

for i in range(NUM_TRANSACTIONS):
    customer = random.choice(customers)
    merchant = random.choice(merchants)
    
    # Determine if this is a fraudulent transaction (5% fraud rate)
    is_fraud = random.random() < 0.05
    
    # Base amount on customer profile
    if is_fraud:
        # Fraudulent transactions are usually higher and in high-risk merchants
        amount = float(customer["avg_transaction_amount"]) * float(random.uniform(3, 10))
        merchant = random.choice([m for m in merchants if m["risk_level"] == "high"])
    else:
        # Normal transactions
        if random.random() < 0.9:
            # 90% are normal
            amount = float(customer["avg_transaction_amount"]) * float(random.uniform(0.3, 1.5))
        else:
            # 10% are legitimate high-value (false positive candidates)
            amount = float(customer["avg_transaction_amount"]) * float(random.uniform(2, 4))
    
    # Determine country
    if random.random() < 0.85:
        country = customer["home_country"]
    else:
        country = merchant["country"]
    
    transaction_time = base_time + timedelta(
        days=random.randint(0, 30),
        hours=random.randint(0, 23),
        minutes=random.randint(0, 59)
    )
    
    transactions_data.append({
        "transaction_id": f"T{i+1:08d}",
        "customer_id": customer["customer_id"],
        "merchant_id": merchant["merchant_id"],
        "amount": builtins.round(float(amount), 2),
        "currency": "USD",
        "country": country,
        "timestamp": transaction_time,
        "is_fraud_actual": 1 if is_fraud else 0  # Ground truth (hidden from system)
    })

transactions_df = spark.createDataFrame(transactions_data)
transactions_df = transactions_df.orderBy("timestamp")

# Save as source for streaming
transactions_df.write.format("delta").mode("overwrite").saveAsTable("transactions_source")

print(f"✅ Generated {NUM_TRANSACTIONS} transactions")
print(f"📊 Fraud Rate: {transactions_df.filter('is_fraud_actual = 1').count() / NUM_TRANSACTIONS * 100:.2f}%")

display(transactions_df.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Create Customer Intent Table (Initially Empty)

# COMMAND ----------

# Schema for customer intent
intent_schema = StructType([
    StructField("customer_id", StringType(), False),
    StructField("intent_type", StringType(), False),
    StructField("merchant_category", StringType(), True),
    StructField("country", StringType(), True),
    StructField("valid_from", TimestampType(), False),
    StructField("valid_until", TimestampType(), False),
    StructField("created_at", TimestampType(), False)
])

# Create empty intent table
intent_df = spark.createDataFrame([], intent_schema)
intent_df.write.format("delta").mode("overwrite").saveAsTable("customer_intent")

print("✅ Customer intent table created (empty)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Summary Statistics

# COMMAND ----------

print("=" * 60)
print("📊 DATA GENERATION COMPLETE")
print("=" * 60)
print(f"✅ Customers: {spark.table('customer_profiles').count()}")
print(f"✅ Merchants: {spark.table('merchants').count()}")
print(f"✅ Transactions: {spark.table('transactions_source').count()}")
print(f"✅ Customer Intents: {spark.table('customer_intent').count()}")
print("=" * 60)

# Show distribution
print("\n📈 Merchant Risk Distribution:")
display(spark.table('merchants').groupBy('risk_level').count().orderBy('risk_level'))

print("\n📈 Transaction Amount Distribution:")
display(spark.table('transactions_source').selectExpr(
    "case when amount < 100 then '<$100' " +
    "when amount < 500 then '$100-500' " +
    "when amount < 1000 then '$500-1K' " +
    "else '>$1K' end as amount_range"
).groupBy('amount_range').count())

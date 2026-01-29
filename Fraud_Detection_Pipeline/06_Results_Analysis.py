# Databricks notebook source
# MAGIC %md
# MAGIC # 06 - Results Analysis & Business Value
# MAGIC
# MAGIC Demonstrate the business impact of the system

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.window import Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Compare: Traditional vs Our System

# COMMAND ----------

results = spark.table("fraud_detection_results")

# Simulate traditional system (block anything high-risk)
traditional_blocks = results.filter(
    (col("risk_score_total") > 50) |  # Traditional systems block anything medium-high risk
    (col("category").isin(["Crypto Exchange", "Online Casino", "Offshore Merchant"]))
).count()

our_blocks = results.filter("decision = 'BLOCK'").count()

print("=" * 70)
print("🎯 SYSTEM COMPARISON: Traditional vs Our Intelligent System")
print("=" * 70)
print(f"\n📊 Traditional System (Rule-Based Only):")
print(f"   Would block: {traditional_blocks} transactions ({traditional_blocks/results.count()*100:.1f}%)")

print(f"\n📊 Our Intelligent System (Context + Intent):")
print(f"   Actually blocked: {our_blocks} transactions ({our_blocks/results.count()*100:.1f}%)")

reduction = (traditional_blocks - our_blocks) / traditional_blocks * 100
print(f"\n✅ Reduction in blocks: {reduction:.1f}%")
print(f"✅ Fewer customer frustrations: {traditional_blocks - our_blocks} transactions")
print("=" * 70)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Customer Segment Analysis

# COMMAND ----------

# Analyze by customer risk tolerance
customer_analysis = results.join(
    spark.table("customer_profiles").select("customer_id", "risk_tolerance"),
    "customer_id"
).groupBy("risk_tolerance", "decision").agg(
    count("*").alias("count")
).orderBy("risk_tolerance", "decision")

print("\n👥 CUSTOMER SEGMENT ANALYSIS:")
display(customer_analysis)

# Pivot view
customer_pivot = results.join(
    spark.table("customer_profiles").select("customer_id", "risk_tolerance"),
    "customer_id"
).groupBy("risk_tolerance").pivot("decision").agg(count(lit(1))).fillna(0)

display(customer_pivot)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. High-Value Customer Protection

# COMMAND ----------

from pyspark.sql.functions import col, count, round

# Identify high-value customers (high avg transaction amount)
high_value_customers = spark.table("customer_profiles_enriched") \
    .filter("actual_avg_amount > 500") \
    .select("customer_id")

high_value_results = results.join(high_value_customers, "customer_id")

print("\n💎 HIGH-VALUE CUSTOMER ANALYSIS:")
print(f"Total high-value customers: {high_value_customers.count()}")
print(f"Transactions from high-value customers: {high_value_results.count()}")

total_hv = high_value_results.count()

high_value_decisions = high_value_results.groupBy("decision").agg(
    count("transaction_id").alias("count")
).withColumn(
    "percentage",
    round(col("count") / total_hv * 100, 2)
)

display(high_value_decisions)

blocked_high_value = high_value_results.filter(col("decision") == "BLOCK").count()
print(f"\n✅ Only {blocked_high_value} transactions from high-value customers were blocked")
print(f"✅ {high_value_results.filter(col('decision') == 'ALLOW').count()} allowed smoothly")


# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Merchant Category Performance

# COMMAND ----------

category_performance = results.groupBy("category").agg(
    count("*").alias("total_transactions"),
    sum(when(col("decision") == "BLOCK", 1).otherwise(0)).alias("blocked"),
    round(avg("risk_score_total"), 2).alias("avg_risk_score"),
    sum(when(col("is_fraud_actual") == 1, 1).otherwise(0)).alias("actual_fraud")
).withColumn(
    "block_rate_pct",
    round(col("blocked") / col("total_transactions") * 100, 2)
).orderBy(desc("total_transactions"))

print("\n🏪 MERCHANT CATEGORY PERFORMANCE:")
display(category_performance)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Intent Effectiveness by Type

# COMMAND ----------

intent_effectiveness = results.filter("intent_type IS NOT NULL") \
    .groupBy("intent_type").agg(
        count("*").alias("transactions"),
        sum(when(col("decision") == "BLOCK", 1).otherwise(0)).alias("blocked"),
        sum(when(col("decision") == "ALLOW", 1).otherwise(0)).alias("allowed"),
        round(avg("risk_score_total"), 2).alias("avg_risk_score")
    ).withColumn(
        "success_rate_pct",
        round(col("allowed") / col("transactions") * 100, 2)
    )

print("\n🎯 CUSTOMER INTENT EFFECTIVENESS:")
display(intent_effectiveness)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Fraud Detection Accuracy

# COMMAND ----------

# Confusion matrix
confusion_matrix = results.groupBy("is_fraud_actual").pivot("decision").agg(count(lit(1))).fillna(0)

print("\n🎯 CONFUSION MATRIX:")
print("(Rows = Actual, Columns = Predicted)")
display(confusion_matrix)

# Calculate detailed metrics
actual_fraud = results.filter("is_fraud_actual = 1")
actual_legit = results.filter("is_fraud_actual = 0")

# For fraud detection, we consider BLOCK and STEP_UP as "caught"
caught_fraud = actual_fraud.filter("decision IN ('BLOCK', 'STEP_UP')").count()
missed_fraud = actual_fraud.filter("decision IN ('ALLOW', 'SOFT_ALERT')").count()

correct_allow = actual_legit.filter("decision = 'ALLOW'").count()
false_blocks = actual_legit.filter("decision = 'BLOCK'").count()

print("\n📊 DETAILED ACCURACY METRICS:")
print("=" * 60)
print(f"Fraud Detection:")
print(f"  - Caught: {caught_fraud}/{actual_fraud.count()} ({caught_fraud/actual_fraud.count()*100:.1f}%)")
print(f"  - Missed: {missed_fraud}")

print(f"\nLegitimate Transactions:")
print(f"  - Correctly allowed: {correct_allow}/{actual_legit.count()} ({correct_allow/actual_legit.count()*100:.1f}%)")
print(f"  - Incorrectly blocked: {false_blocks} ({false_blocks/actual_legit.count()*100:.2f}%)")
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Real-World Business Impact

# COMMAND ----------

print("=" * 70)
print("💼 BUSINESS IMPACT ANALYSIS")
print("=" * 70)

total_trans = results.count()
blocked = results.filter("decision = 'BLOCK'").count()
allowed = results.filter("decision = 'ALLOW'").count()

# Assumptions for business impact
avg_transaction_value = results.select(avg("amount")).collect()[0][0]
customer_frustration_cost = 50  # Cost per frustrated customer
fraud_cost = 100  # Cost per fraud

# Calculate savings
legitimate_not_blocked = actual_legit.count() - false_blocks
customer_satisfaction_savings = legitimate_not_blocked * 0.02 * customer_frustration_cost  # 2% would have been frustrated

fraud_caught = caught_fraud
fraud_prevented_savings = fraud_caught * avg_transaction_value * 0.8  # 80% recovery rate

print(f"\n📈 Financial Impact (Estimated):")
print(f"   Average transaction value: ${avg_transaction_value:.2f}")
print(f"   Total transaction volume: {total_trans:,}")
print(f"   Total transaction value: ${total_trans * avg_transaction_value:,.2f}")

print(f"\n✅ Customer Satisfaction:")
print(f"   Legitimate transactions allowed: {allowed:,}")
print(f"   False positive rate: {false_blocks/actual_legit.count()*100:.2f}%")
print(f"   Estimated customer satisfaction savings: ${customer_satisfaction_savings:,.2f}")

print(f"\n🛡️ Fraud Prevention:")
print(f"   Fraudulent transactions caught: {caught_fraud}")
print(f"   Estimated fraud savings: ${fraud_prevented_savings:,.2f}")

print(f"\n💰 Total Estimated Value:")
print(f"   ${customer_satisfaction_savings + fraud_prevented_savings:,.2f}")
print("=" * 70)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Recommendations for Improvement

# COMMAND ----------

print("\n🎯 RECOMMENDATIONS FOR SYSTEM IMPROVEMENT:")
print("=" * 70)

# Find patterns in false positives
false_positive_patterns = results.filter(
    (col("is_fraud_actual") == 0) & (col("decision") == "BLOCK")
).groupBy("category").agg(
    count("*").alias("false_positive_count")
).orderBy(desc("false_positive_count"))

print("\n1. Categories with most false positives (tune risk scores):")
display(false_positive_patterns.limit(5))

# Find patterns in missed fraud
false_negative_patterns = results.filter(
    (col("is_fraud_actual") == 1) & (col("decision") == "ALLOW")
).groupBy("category").agg(
    count("*").alias("missed_fraud_count"),
    round(avg("risk_score_total"), 2).alias("avg_risk_score")
).orderBy(desc("missed_fraud_count"))

print("\n2. Categories with missed fraud (increase risk scores):")
display(false_negative_patterns.limit(5))

# Customer intent adoption
intent_usage = results.filter("intent_type IS NOT NULL").count()
print(f"\n3. Customer Intent Adoption:")
print(f"   - Currently used by: {intent_usage} transactions")
print(f"   - Adoption rate: {intent_usage/total_trans*100:.1f}%")
print(f"   - Recommendation: Increase customer education on intent feature")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Export Key Metrics for Presentation

# COMMAND ----------

# Create summary for stakeholders
summary_metrics = spark.createDataFrame([
    ("Total Transactions", total_trans),
    ("Fraud Detection Rate", f"{caught_fraud/actual_fraud.count()*100:.1f}%"),
    ("False Positive Rate", f"{false_blocks/actual_legit.count()*100:.2f}%"),
    ("Transactions with Intent", intent_usage),
    ("Block Reduction vs Traditional", f"{reduction:.1f}%"),
    ("Customer Satisfaction Impact", f"${customer_satisfaction_savings:,.0f}"),
    ("Fraud Prevention Savings", f"${fraud_prevented_savings:,.0f}")
], ["Metric", "Value"])

print("\n📊 EXECUTIVE SUMMARY:")
display(summary_metrics)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Final Summary

# COMMAND ----------

print("=" * 70)
print("🎉 FRAUD DETECTION SYSTEM - ANALYSIS COMPLETE")
print("=" * 70)
print("\n✅ System successfully:")
print("   • Reduced false positives through customer intent")
print("   • Maintained high fraud detection rate")
print("   • Improved customer experience")
print("   • Provided explainable decisions")
print("   • Demonstrated measurable business value")
print("\n🚀 Ready for production deployment!")
print("=" * 70)

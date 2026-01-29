# Databricks notebook source
# MAGIC %md
# MAGIC # 05 - Fraud Detection Dashboard
# MAGIC
# MAGIC Visual analysis of system performance

# COMMAND ----------

from pyspark.sql.functions import *
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Set style
sns.set_style("whitegrid")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Overall System Metrics

# COMMAND ----------

results = spark.table("fraud_detection_results")
total_transactions = results.count()

print("=" * 70)
print("🎯 FRAUD DETECTION SYSTEM - OVERALL METRICS")
print("=" * 70)
print(f"Total Transactions Processed: {total_transactions:,}")
print(f"Actual Fraud Rate: {results.filter('is_fraud_actual = 1').count() / total_transactions * 100:.2f}%")
print("=" * 70)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Decision Distribution

# COMMAND ----------

decision_stats = results.groupBy("decision").agg(
    count("*").alias("count"),
    round((count("*") / total_transactions * 100), 2).alias("percentage")
).orderBy(
    when(col("decision") == "ALLOW", 1)
    .when(col("decision") == "SOFT_ALERT", 2)
    .when(col("decision") == "STEP_UP", 3)
    .otherwise(4)
)

print("\n📊 DECISION DISTRIBUTION:")
display(decision_stats)

# Visualize
decision_pd = decision_stats.toPandas()
plt.figure(figsize=(10, 6))
colors = {'ALLOW': '#2ecc71', 'SOFT_ALERT': '#f39c12', 'STEP_UP': '#e67e22', 'BLOCK': '#e74c3c'}
bars = plt.bar(decision_pd['decision'], decision_pd['count'], 
               color=[colors.get(d, 'gray') for d in decision_pd['decision']])
plt.xlabel('Decision', fontsize=12, fontweight='bold')
plt.ylabel('Number of Transactions', fontsize=12, fontweight='bold')
plt.title('Transaction Decisions Distribution', fontsize=14, fontweight='bold')
plt.xticks(rotation=0)
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height):,}',
            ha='center', va='bottom', fontweight='bold')
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Customer Intent Impact

# COMMAND ----------

intent_comparison = results.groupBy(
    when(col("intent_type").isNotNull(), "With Intent ✅")
    .otherwise("Without Intent ❌").alias("intent_status")
).agg(
    count("*").alias("transactions"),
    round(avg("risk_score_total"), 2).alias("avg_risk_score"),
    sum(when(col("decision") == "BLOCK", 1).otherwise(0)).alias("blocked"),
    round(sum(when(col("decision") == "BLOCK", 1).otherwise(0)) / count("*") * 100, 2).alias("block_rate_pct")
)

print("\n🎯 CUSTOMER INTENT IMPACT:")
display(intent_comparison)

# Visualize block rate comparison
intent_pd = intent_comparison.toPandas()
plt.figure(figsize=(10, 6))
x = range(len(intent_pd))
plt.bar(x, intent_pd['block_rate_pct'], color=['#e74c3c', '#2ecc71'])
plt.xlabel('Intent Status', fontsize=12, fontweight='bold')
plt.ylabel('Block Rate (%)', fontsize=12, fontweight='bold')
plt.title('Block Rate: With vs Without Customer Intent', fontsize=14, fontweight='bold')
plt.xticks(x, intent_pd['intent_status'])
for i, v in enumerate(intent_pd['block_rate_pct']):
    plt.text(i, v + 0.5, f'{v}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. False Positive Analysis

# COMMAND ----------

# False Positive = Legitimate transaction (is_fraud_actual=0) but BLOCKED
false_positives = results.filter(
    (col("is_fraud_actual") == 0) & (col("decision") == "BLOCK")
).count()

# True Positive = Actual fraud (is_fraud_actual=1) and BLOCKED or STEP_UP
true_positives = results.filter(
    (col("is_fraud_actual") == 1) & (col("decision").isin(["BLOCK", "STEP_UP"]))
).count()

# False Negative = Actual fraud but ALLOWED
false_negatives = results.filter(
    (col("is_fraud_actual") == 1) & (col("decision") == "ALLOW")
).count()

# True Negative = Legitimate and ALLOWED
true_negatives = results.filter(
    (col("is_fraud_actual") == 0) & (col("decision") == "ALLOW")
).count()

print("\n🎯 SYSTEM PERFORMANCE METRICS:")
print("=" * 60)
print(f"True Positives (Caught Fraud): {true_positives}")
print(f"False Positives (Blocked Legitimate): {false_positives}")
print(f"True Negatives (Allowed Legitimate): {true_negatives}")
print(f"False Negatives (Missed Fraud): {false_negatives}")
print("=" * 60)

# Calculate metrics
total_fraud = results.filter("is_fraud_actual = 1").count()
total_legit = results.filter("is_fraud_actual = 0").count()

precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
false_positive_rate = false_positives / total_legit if total_legit > 0 else 0

print(f"\n📈 Key Metrics:")
print(f"Precision: {precision:.2%} (How many blocked transactions were actually fraud)")
print(f"Recall: {recall:.2%} (How many frauds were caught)")
print(f"False Positive Rate: {false_positive_rate:.2%} (Legitimate transactions incorrectly blocked)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Risk Score Distribution

# COMMAND ----------

# Get risk score distribution by decision
risk_dist = results.select("decision", "risk_score_total").toPandas()

plt.figure(figsize=(12, 6))
for decision in ['ALLOW', 'SOFT_ALERT', 'STEP_UP', 'BLOCK']:
    data = risk_dist[risk_dist['decision'] == decision]['risk_score_total']
    if len(data) > 0:
        plt.hist(data, bins=20, alpha=0.6, label=decision)

plt.xlabel('Risk Score', fontsize=12, fontweight='bold')
plt.ylabel('Number of Transactions', fontsize=12, fontweight='bold')
plt.title('Risk Score Distribution by Decision', fontsize=14, fontweight='bold')
plt.legend()
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. High-Risk Merchants Analysis

# COMMAND ----------

high_risk_merchants = results.join(
    spark.table("merchants").select("merchant_id", "risk_level"),
    "merchant_id"
).groupBy("risk_level", "decision").agg(
    count("*").alias("count")
).orderBy("risk_level", "decision")

print("\n🏪 HIGH-RISK MERCHANT ANALYSIS:")
display(high_risk_merchants)

# Pivot for better visualization
merchant_pivot = results.join(
    spark.table("merchants").select("merchant_id", "risk_level"),
    "merchant_id"
).groupBy("risk_level").pivot("decision").agg(count(lit(1))).fillna(0)

display(merchant_pivot)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Sample Transactions with Explanations

# COMMAND ----------

print("\n📋 SAMPLE TRANSACTIONS WITH RISK EXPLANATIONS:")
print("\n✅ ALLOWED Transactions:")
display(
    results.filter("decision = 'ALLOW'")
    .select("transaction_id", "customer_id", "merchant_name", "amount", 
            "risk_score_total", "risk_factors", "decision_reason")
    .limit(5)
)

print("\n⚠️ BLOCKED Transactions:")
display(
    results.filter("decision = 'BLOCK'")
    .select("transaction_id", "customer_id", "merchant_name", "amount", 
            "risk_score_total", "risk_factors", "decision_reason", "is_fraud_actual")
    .limit(5)
)

print("\n🎯 Transactions WITH Customer Intent:")
display(
    results.filter("intent_type IS NOT NULL")
    .select("transaction_id", "customer_id", "merchant_name", "amount", 
            "intent_type", "risk_score_total", "decision")
    .limit(5)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Time Series Analysis

# COMMAND ----------

# Transactions over time
time_series = results.groupBy(
    date_trunc("hour", "timestamp").alias("hour")
).agg(
    count("*").alias("total_transactions"),
    sum(when(col("decision") == "BLOCK", 1).otherwise(0)).alias("blocked")
).orderBy("hour")

time_pd = time_series.toPandas()

plt.figure(figsize=(14, 6))
plt.plot(time_pd['hour'], time_pd['total_transactions'], label='Total Transactions', linewidth=2)
plt.plot(time_pd['hour'], time_pd['blocked'], label='Blocked', linewidth=2, color='red')
plt.xlabel('Time', fontsize=12, fontweight='bold')
plt.ylabel('Number of Transactions', fontsize=12, fontweight='bold')
plt.title('Transaction Volume Over Time', fontsize=14, fontweight='bold')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9. Key Insights Summary

# COMMAND ----------

print("=" * 70)
print("📊 KEY INSIGHTS")
print("=" * 70)

# Calculate insights
total_with_intent = results.filter("intent_type IS NOT NULL").count()
blocked_with_intent = results.filter("intent_type IS NOT NULL AND decision = 'BLOCK'").count()
blocked_without_intent = results.filter("intent_type IS NULL AND decision = 'BLOCK'").count()
total_without_intent = results.filter("intent_type IS NULL").count()

print(f"\n1. Customer Intent Impact:")
print(f"   - Transactions with customer intent: {total_with_intent}")
print(f"   - Block rate WITH intent: {blocked_with_intent/total_with_intent*100:.2f}%")
print(f"   - Block rate WITHOUT intent: {blocked_without_intent/total_without_intent*100:.2f}%")
print(f"   - 🎯 Intent reduces blocks by: {(1 - (blocked_with_intent/total_with_intent)/(blocked_without_intent/total_without_intent))*100:.1f}%")

print(f"\n2. System Performance:")
print(f"   - False Positive Rate: {false_positive_rate:.2%}")
print(f"   - Fraud Detection Rate: {recall:.2%}")
print(f"   - Precision: {precision:.2%}")

print(f"\n3. Customer Experience:")
total_allowed = results.filter("decision = 'ALLOW'").count()
print(f"   - {total_allowed/total_transactions*100:.1f}% of transactions approved instantly")
print(f"   - Only {false_positives} legitimate transactions incorrectly blocked")

print("\n" + "=" * 70)

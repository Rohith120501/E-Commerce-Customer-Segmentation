# Customer Segmentation using K-Means Clustering

An unsupervised machine learning project that groups e-commerce customers into segments based on their purchasing behavior, so the business can run personalized marketing instead of treating every customer the same.

## 📌 Overview

E-commerce customers differ in income, spending habits, purchase frequency and engagement. Treating them all alike leads to wasted marketing spend. This project uses K-Means clustering to find natural customer groups, profiles each group, and recommends a targeted strategy for each one.

## 📊 Dataset

- **Type:** synthetic e-commerce dataset (does not represent real customer data)
- **Size:** 600 customers × 13 attributes
- **Data quality:** no null values and no duplicates

| Group | Columns |
|---|---|
| Demographics | age, gender, city |
| Financial | annual_income_inr, spending_score |
| Purchase behavior | purchase_frequency_per_month, average_order_value_inr, annual_spend_inr, days_since_last_purchase |
| Engagement | website_visits_per_month, prime_member, preferred_category |

## ⚙️ Workflow

1. **Data inspection:** checked shape, data types, nulls, duplicates and unique values.
2. **Univariate analysis:** histograms and boxplots for all features. Purchase frequency, order value, annual spend, recency and website visits were right-skewed.
3. **Bivariate and correlation analysis:** scatterplots and a correlation heatmap to understand relationships between features.
4. **Outlier detection:** IQR method on all numeric features (0% to 2.5% outliers per feature). Outliers were kept, since they likely reflect genuine customer behavior.
5. **Feature selection:** 5 behavioral features: annual income, spending score, purchase frequency, average order value and annual spend.
6. **Scaling:** StandardScaler, since K-Means is distance-based and sensitive to feature scale.
7. **Choosing K:** Elbow Method (K = 1 to 10) and Silhouette Score (K = 2 to 10), plus a comparison of cluster sizes and profiles for K = 2, 3 and 4.
8. **Final model:** K-Means with K = 3 (`k-means++`, `n_init=10`, `random_state=42`).
9. **Visualization:** cluster scatterplots and a 2D PCA projection.
10. **Profiling:** segment averages plus gender, Prime membership and product category distributions per segment.
11. **Prediction:** assigned new customers to existing segments using the trained scaler and model.

## 🔍 Key EDA Insights

- Purchase frequency and website visits were strongly correlated (0.81).
- Average order value and website visits were negatively correlated (-0.66).
- Annual income had almost no linear relationship with annual spend (0.08), so income alone does not predict spending.
- Prime and non-Prime members had nearly identical average annual spend (₹85,927 vs. ₹86,954), so Prime status was left out of the clustering features and used only for profiling.

## 🎯 Choosing the Number of Clusters

| K | Silhouette Score |
|---|---|
| 2 | 0.3419 |
| **3** | **0.3022** |
| 4 | 0.2854 |
| 5 | 0.2965 |

The elbow curve flattened around K = 3 to 4. K = 2 had the highest silhouette score but produced only two broad groups. K = 3 was chosen as the best balance between cluster quality and business interpretability.

**Final model:** WCSS = 1,392.61, Silhouette Score = 0.30

## 👥 Customer Segments

| Metric | High-Value Shoppers | Highly Frequent Shoppers | Low-Spend Occasional Shoppers |
|---|---|---|---|
| Customers | 174 (29.0%) | 166 (27.7%) | 260 (43.3%) |
| Avg annual income | ₹4,12,995 | ₹9,03,777 | ₹5,74,701 |
| Avg spending score | 54.94 | 79.08 | 50.12 |
| Purchases per month | 3.68 | 13.01 | 3.96 |
| Avg order value | ₹2,859 | ₹676 | ₹1,342 |
| Avg annual spend | ₹1,18,225 | ₹1,00,371 | ₹56,033 |
| Days since last purchase | 5.03 | 16.53 | 7.38 |
| Website visits per month | 7.32 | 24.87 | 11.23 |
| Share of total spend | 39.7% | 32.2% | 28.1% |

## 💼 Business Recommendations

**High-Value Shoppers.** They have the highest annual spend and order value despite the lowest average income, and contribute about 40% of total spending. Retain them with loyalty rewards, exclusive offers and premium product recommendations.

**Highly Frequent Shoppers.** They buy about 13 times a month and visit the site most often, but place small orders. Raise their order value with product bundles, cross-selling, subscriptions and minimum-order incentives.

**Low-Spend Occasional Shoppers.** This is the largest segment, with the lowest spend and spending score. Re-engage them with targeted discounts, seasonal promotions, cashback offers and personalized recommendations.

## 🛠️ Tech Stack

- Python
- pandas, NumPy
- Matplotlib, Seaborn
- scikit-learn (StandardScaler, KMeans, silhouette_score, PCA)
- Jupyter Notebook

## 🚀 How to Run

1. Clone the repository.
2. Install the dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
3. Place the dataset CSV in the project folder and update the file path in the `pd.read_csv(...)` cell.
4. Open and run the notebook:
   ```bash
   jupyter notebook "E-Commerce Customer Segmentation.ipynb"
   ```

## 🔮 Future Improvements

- Compare K-Means with other clustering methods such as DBSCAN, Agglomerative Clustering and Gaussian Mixture Models.
- Add RFM (Recency, Frequency, Monetary) features for a more standard segmentation approach.
- Include categorical features such as preferred category and city using suitable encoding.
- Test cluster stability across different random seeds and data samples.
- Build a dashboard (for example in Power BI) to track segments over time.

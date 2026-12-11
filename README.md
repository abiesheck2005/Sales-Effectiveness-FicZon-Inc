Sales Effectiveness: Lead Quality Prediction

Project Overview
**FicZon Inc.**, an IT solutions provider offering both on-premises and SaaS products, generates most of its leads through digital channels. Due to increasing market competition and reliance on manual lead categorization, sales efficiency has declined. 

The goal of this project is to analyze historical lead data and build a Machine Learning classification pipeline to automatically pre-categorize incoming leads into **High Potential** or **Low Potential**, allowing sales teams to prioritize high-intent prospects in real time.

---

Dataset Summary
* **Source:** MySQL Database (`project_sales.data`)
* **Raw Dimensions:** 7,422 rows × 9 columns (`Created`, `Product_ID`, `Source`, `Mobile`, `EMAIL`, `Sales_Agent`, `Location`, `Delivery_Mode`, `Status`)
* **Cleaned Dimensions:** 7,328 rows × 7 core columns (spanning 2018)
* **Target Variable (`Lead_Potential`):** Derived from `Status` (~30% High Potential vs. ~70% Low Potential):
  * **High Potential (2,199 leads):** `Potential`, `In Progress Positive`, `Converted`
  * **Low Potential (5,129 leads):** `Junk Lead`, `Not Responding`, `Just Enquiry`, `Long Term`, `In Progress Negative`, `Lost`, `Open`

---

Key Exploratory Insights
* **Channel Performance:** High-volume channels like `Call` (2,592 leads), `Live Chat Messaging` (1,828 leads), and `Website & Forms` (1,702 leads) attract a large share of low-intent inquiries. Conversely, `Referral` and `Existing Clients & Customers` deliver much higher conversion efficiency per lead.
* **Product Trends:** Top products (`Product_ID` 18, 15, 19, 9, and 27) drive the bulk of demand. `Product_ID` 19 (~46% conversion) and `Product_ID` 9 (~40% conversion) outperform the ~30% company average, whereas `Product_ID` 15 generates high volume (~1,500 leads) but converts at less than 5%.
* **Sales Agent Efficiency:** `Sales-Agent-9` achieved the highest conversion rate (~56% High Potential out of 878 leads), whereas high-volume agents like `Sales-Agent-5` converted at ~19%.
* **Timing & Seasonality:** Lead activity peaks on weekdays (Monday–Friday) and between **12:00 PM and 7:00 PM** (peaking at ~34.5% conversion around 3:00–4:00 PM). Early morning inquiries (3:00–6:00 AM) rarely convert (~6%–11%).
* **Geography & Delivery:** Domestic leads (major Indian cities) and `Mode-5` / `Mode-1` delivery modes dominate overall volume.

---

Data Preprocessing & Feature Engineering
1. **Data Cleaning:**
   * Removed 2 exact duplicate rows and replaced empty strings with `NaN`, dropping 92 incomplete rows (<1.3% of dataset).
   * Standardized `Status` casing (merging `CONVERTED` and `converted`).
   * Dropped `Mobile` and `EMAIL` due to heavy masking and corruption (`XXXXXXX`, `#VALUE!`).
2. **Feature Engineering:**
   * **Channel Grouping:** Consolidated 25 granular `Source` values into 9 business `Channel` categories.
   * **Location Scope:** Grouped 17 cities/regions into 3 macro categories (`Domestic`, `International`, `Others`).
   * **Cyclical Time Encoding:** Extracted `Hour`, `Day`, `Day_of_week`, and `Month` from `Created`, applying sine/cosine transformations (`sin`/`cos`) to preserve temporal continuity.
3. **Splitting & Encoding (Leakage-Free):**
   * Sorted records chronologically by timestamp and split into **70% Train** (5,129 rows), **15% Validation** (1,099 rows), and **15% Test** (1,100 rows) to prevent temporal data leakage.
   * Applied One-Hot Encoding (`pd.get_dummies`) aligned with `.reindex(fill_value=0)` across splits (65 total features).
   * Balanced the training set using **SMOTE** (`{0: 3764, 1: 1365}` → `{0: 3764, 1: 3764}`).

---

Model

Validation Comparison (Focused on High Potential Class)
| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.6970** | **0.5813** | **0.6569** | **0.6168** |
| Random Forest | 0.7152 | 0.6820 | 0.4363 | 0.5321 |
| Support Vector (SVC) | 0.7143 | 0.6926 | 0.4142 | 0.5184 |
| Gradient Boosting | 0.6915 | 0.6264 | 0.4191 | 0.5022 |
| Decision Tree | 0.5933 | 0.4393 | 0.3456 | 0.3868 |
| XGBoost | 0.6606 | 0.6036 | 0.2500 | 0.3536 |

Final Selection & Test Results

* **Winning Model:** **Logistic Regression** was selected because it achieved the highest **High Potential F1-Score (0.6168)** and **Recall (65.69%)**, minimizing missed sales opportunities compared to tree-based models.
* **Unseen Test Set Performance (1,100 future leads):**
  * **Accuracy:** 69.45%
  * **High Potential Recall:** 70.0%
  * **High Potential Precision:** 59.0%
  * **High Potential F1-Score:** 0.64
* **Deployment Artifact:** Serialized as `sales_lead_model.pkl` containing both the trained model and the 65 expected feature column names.

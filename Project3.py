import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

def title(text):
    print("\n=====", text, "=====")

# Data
df = pd.DataFrame({
    "Customer_ID": range(101, 113),
    "City": ["Chennai", "Trichy", "Madurai"] * 4,
    "Membership": ["Gold", "Bronze", "Silver", "Bronze"] * 3,
    "Visits": [8, 1, 5, 2, 7, 1, 6, 2, 9, 2, 10, 1],
    "Spending": [4500, 500, 2800, 900, 4000, 700, 3500, 800, 5000, 600, 75000, 400],
    "Orders": [5, 1, 4, 2, 5, 1, 4, 2, 6, 1, 15, 1],
    "Complaints": [0, 2, 0, 1, 0, 3, 0, 2, 0, 2, 0, 3],
    "Favourite_Colour": ["Red", "Blue", "Green"] * 4,
    "Account_Closed": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    "Churned": ["No", "Yes"] * 6
})
title("Original Data")
print(df.to_string(index=False))

# 9. Outliers (IQR method)
title("Outliers")
Q1 = df["Spending"].quantile(0.25)
Q3 = df["Spending"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
is_outlier = (df["Spending"] < lower) | (df["Spending"] > upper)
print("Lower:", lower, " Upper:", upper)
print(df.loc[is_outlier, ["Customer_ID", "Spending"]].to_string(index=False))
df = df[~is_outlier].copy()

# 10. Feature Engineering
title("Feature Engineering")
df["Avg_Order_Value"] = (df["Spending"] / df["Orders"]).round(2)
print(df[["Customer_ID", "Spending", "Orders", "Avg_Order_Value"]].to_string(index=False))

# 5. Label Encoding
title("Label Encoding")
encoder = LabelEncoder()
df["Membership_Code"] = encoder.fit_transform(df["Membership"])
print(df[["Membership", "Membership_Code"]].drop_duplicates().to_string(index=False))

# 6. One Hot Encoding
title("One Hot Encoding")
df = pd.get_dummies(df, columns=["City"], dtype=int)
city_cols = [c for c in df.columns if c.startswith("City_")]
print(df[city_cols].head().to_string(index=False))

# 3, 11, 12. Feature & Target, Feature Selection, Data Leakage
title("Features and Target")
features = ["Visits", "Spending", "Complaints",
            "Avg_Order_Value", "Membership_Code"] + city_cols
X = df[features]
y = df["Churned"]
print("Selected features:", features)
print("Removed: Customer_ID, Favourite_Colour (not useful)")
print("Removed: Account_Closed (data leakage)")
print("Target: Churned")

# 4. Train Test Split
title("Train Test Split")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
print("Training records:", len(X_train))
print("Testing records :", len(X_test))

# 7. Min Max Scaler (fit only on training data)
title("Min Max Scaler")
minmax = MinMaxScaler()
X_train_scaled = minmax.fit_transform(X_train)
X_test_scaled = minmax.transform(X_test)
print(X_train_scaled[:3, :3].round(2))

# 8. Standard Scaler
title("Standard Scaler")
standard = StandardScaler()
print(standard.fit_transform(X_train[["Spending"]])[:5].round(2))

# 1. Supervised Learning
title("Supervised Learning: Decision Tree")
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)
pred = model.predict(X_test_scaled)
print("Actual   :", list(y_test))
print("Predicted:", pred.tolist())
print("Accuracy :", model.score(X_test_scaled, y_test))

new = pd.DataFrame([[1, 600, 2, 600, 0, 1, 0, 0]], columns=features)
print("New customer churn:", model.predict(minmax.transform(new))[0])

# 2. Unsupervised Learning
title("Unsupervised Learning: KMeans")
group_data = StandardScaler().fit_transform(df[["Visits", "Spending"]])
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Group"] = kmeans.fit_predict(group_data)
print(df[["Customer_ID", "Visits", "Spending", "Group"]].to_string(index=False))
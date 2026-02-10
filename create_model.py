import pandas as pd
import numpy as np
import pickle
from sklearn.tree import DecisionTreeRegressor

# Load and preprocess data like in the notebook
train = pd.read_csv("train.csv")

# Drop columns with null values
df = pd.DataFrame(train)
df.drop("Outlet_Size", axis=1, inplace=True)
df.drop("Item_Weight", axis=1, inplace=True)
df.drop("Item_Identifier", inplace=True, axis=1)

# Encode categorical variables
fat = {"Low Fat": 0, "Regular": 1, "low fat": 0, "LF": 0, "reg": 1}
df.Item_Fat_Content = [fat[item] for item in df.Item_Fat_Content]

itemtype = {'Baking Goods': 0, 'Breads': 1, 'Breakfast': 2, 'Canned': 3, 'Dairy': 4,
            'Frozen Foods': 5, 'Fruits and Vegetables': 6, 'Hard Drinks': 7,
            'Health and Hygiene': 12, 'Household': 11, 'Meat': 10, 'Others': 9, 'Seafood': 8,
            'Snack Foods': 13, 'Soft Drinks': 14, 'Starchy Foods': 15}
df.Item_Type = [itemtype[item] for item in df.Item_Type]

df.drop("Outlet_Identifier", axis=1, inplace=True)

# Calculate outlet age
df["Age_Outlet"] = 2021 - df["Outlet_Establishment_Year"]
df.drop("Outlet_Establishment_Year", axis=1, inplace=True)

# Encode location and outlet type
tier = {'Tier 1': 0, 'Tier 2': 1, 'Tier 3': 2}
df.Outlet_Location_Type = [tier[item] for item in df.Outlet_Location_Type]

market_type = {'Grocery Store': 0, 'Supermarket Type1': 1, 'Supermarket Type2': 2,
               'Supermarket Type3': 3}
df.Outlet_Type = [market_type[item] for item in df.Outlet_Type]

# Handle Item_Visibility outliers
median_visibility = df["Item_Visibility"].median()
df["Item_Visibility"] = df["Item_Visibility"].fillna(median_visibility)

# Train a simple Decision Tree model (compatible with current sklearn)
X = df.drop("Item_Outlet_Sales", axis=1)
y = df["Item_Outlet_Sales"]

model = DecisionTreeRegressor(max_depth=15, min_samples_leaf=100, random_state=42)
model.fit(X, y)

# Save the model
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Model created and saved successfully!")

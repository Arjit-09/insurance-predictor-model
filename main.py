import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import pickle

df = pd.read_csv('insurance.csv')

# print(df.sample(10))

df_feat = df.copy()
# print(df_feat)

# feature 1: Age group
def age_group(age):
    if age<25:
        return "young"
    elif age<45:
        return "adult"
    elif age<60:
        return "middle_aged"
    else:
        "senior"

df_feat["age_group"] = df_feat['age'].apply(age_group)

# feature 2 : Lifestyle Risk
def lifestyle_risk(row):
    if row["smoker"] and row["bmi"] >30:
        return "high"
    elif row["smoker"] and row['bmi'] >27:
        return "medium"
    else:
        return "low"
    
df_feat["lifestyle_risk"] = df_feat.apply(lifestyle_risk, axis=1)

# feature 3: City Tier
# tier_1_regions = ["northwest", "southwest"]
# tier_2_regions = ["northeast", "southeast"]

# def region_tier(region):
#     if region in tier_1_regions:
#         return 1
#     elif region in tier_2_regions:
#         return 2
#     else:
#         return 3
    
# df_feat[region_tier] = df_feat['region'].apply(region_tier)

# df_feat = df_feat.drop(columns=['age','smoker'])(['expenses','bmi','age_group','lifestyle_risk','region','sex'])
df_feat[['expenses','bmi','age','lifestyle_risk','children','region','gender',"insurance_premium_category"]]

# Select features and target
x = df_feat[['expenses','bmi','age','lifestyle_risk','children','region','gender','children']]
y = df_feat[["insurance_premium_category"]]

# Define categorical and numeric features
categorical_features = ["age","lifestyle_risk","gender","region","children"]
numeric_features = ["bmi", "expenses"]

# Create column transformer for CHE
perprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", StandardScaler() , numeric_features)
    ]
)

# Create a pipeline with preprocessing and random forest classifier
pipeline = Pipeline(steps=[
    ("perprocessor", perprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

# Split data and train model
x_train , x_test , y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=1)

pipeline.fit(x_train , y_train)

# Predict and evaluate
y_pred = pipeline.predict(x_test)
print(accuracy_score(y_test, y_pred))

# Save the trained pipeline using pickle
pickle_model_path = 'model.pkl'
with open(pickle_model_path, "wb") as f:
    pickle.dump(pipeline, f)
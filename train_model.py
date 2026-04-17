import pandas as pd
df = pd.read_excel("data/Telco_customer_churn.xlsx")
print(df.head())
print(df.shape)
print(df.columns)

df.columns=df.columns.str.replace(" ","_")
print(df.columns)


drop_cols = [
    "CustomerID",
    "Count",
    "Country",
    "State",
    "City",
    "Zip_Code",
    "Lat_Long",
    "Latitude",
    "Longitude",
    "Churn_Label",
    "Churn_Score",
    "CLTV",
    "Churn_Reason"
]

df=df.drop(columns=drop_cols,axis=1)
print(df.columns)

if "Total_Charges" in df.columns:

   df["Total_Charges"]=pd.to_numeric(df["Total_Charges"],errors='coerce')
   df["Total_Charges"]=df["Total_Charges"].fillna(df["Total_Charges"].median())

X=df.drop(columns="Churn_Value",axis=1)
y=df["Churn_Value"]
print(X.shape)
print(y.shape)
print(y.value_counts)
print(df.dtypes)



categorical_features =  X.select_dtypes(include=["object"]).columns.tolist()   
numerical_features = X.select_dtypes(exclude=["object"]).columns.to_list()

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier


numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
 
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numerical_features),
    ("cat", categorical_transformer, categorical_features)
])

pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])



from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test= train_test_split(X,y,test_size=0.2,random_state=42)

pipeline.fit(X_train,y_train)
print("Model Training completed")


y_pred= pipeline.predict(X_test)

from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
print("Accuracy \n", accuracy_score(y_test,y_pred))
print("Classification Report \n", classification_report(y_test,y_pred))
print("Confusion Matrix \n", confusion_matrix(y_test,y_pred))


import joblib
joblib.dump(pipeline,"Churn_pipeline.pkl")
print("Model saved successfully")
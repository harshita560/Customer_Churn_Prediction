import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline,make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score,StratifiedKFold,GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier
from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
from sklearn.base import clone

#load the dataset
df=pd.read_csv(r"C:\Users\HP\OneDrive\Documents\Custumer Churn\WA_Fn-UseC_-Telco-Customer-Churn.csv")

#data cleaning
df.drop("customerID",axis=1,inplace=True)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(),errors="coerce")

#drop duplicates values
df.drop_duplicates(inplace=True)

#Target Encoding
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})


#Separaring the input and output features
X=df.drop(columns="Churn")
y=df["Churn"]


#separating the string and numerical columns
num_cols=X.select_dtypes(include=["int64","float64"]).columns
str_cols=X.select_dtypes(include="str").columns

#preprocesing numerical columns
num_pipeline=Pipeline([("imputer",SimpleImputer(strategy='most_frequent')),
                       ("scaler",StandardScaler())])
#preprocess categorical columns 
str_pipeline=Pipeline([("imputer",SimpleImputer(strategy='most_frequent')),
                       ("encoder",OneHotEncoder(handle_unknown="ignore",dtype="int"))])

#Column Transformer
preprocesser=ColumnTransformer([("num",num_pipeline,num_cols),
                                ("str",str_pipeline,str_cols)])
df=preprocesser.fit_transform(df)
#models
models={
    "logisticregression":LogisticRegression(),
    "knn":KNeighborsClassifier(),
    "svm":SVC(kernel="rbf"),
    "decisiontree":DecisionTreeClassifier(random_state=42),
   "randomforest":RandomForestClassifier(n_estimators=500,random_state=42,max_depth=None)
}

#splitting the dataset into training and testing set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 10. Compare models using cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


result=[]
for name,algorithm in models.items():
    model=Pipeline([("Preprocessor",preprocesser),
                    ("Classifier",algorithm)])
    model.fit(X_train,y_train)
    y_pred=model.predict(X_test)
    accuracy=accuracy_score(y_test,y_pred)
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )


result.append({"Model":name,"CV F1 Score": scores.mean(),"Accuracy":accuracy*100})
result_df=pd.DataFrame(result)
print(result_df)


result_df = result_df.sort_values(
    by="CV F1 Score",
    ascending=False
)

print("\nMODEL COMPARISON")
print(result_df)

# 12. Select best model
best_name = result_df.iloc[0]["Model"]

best_algorithm = models[best_name]

print("\nBest Model:", best_name)

# 13. Create final pipeline
best_model = Pipeline([
    ("preprocessor", clone(preprocesser)),
    ("classifier", best_algorithm)
])

# 14. Train best model
best_model.fit(X_train, y_train)

# 15. Prediction
y_pred = best_model.predict(X_test)

# 16. Evaluation
print("\nMODEL EVALUATION")

print("Accuracy:", accuracy_score(y_test, y_pred)*100)

print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

print("\nClassification Report")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred))

joblib.dump(best_model,"random_forest_model.pkl")

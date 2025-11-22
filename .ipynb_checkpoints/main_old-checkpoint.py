import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score 

#loading the dataset
housing = pd.read_csv("housing.csv")


#creating a stratified test set
housing['income_cat']= pd.cut(housing["median_income"],
                        bins=[0 , 1.5, 3, 4.5 , 6, np.inf],
                        labels = [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits=1 , test_size=0.2, random_state= 42)

for train_index , test_index  in split.split(housing , housing['income_cat'] ):
    strat_train_set = housing.loc[train_index].drop("income_cat", axis=1)
    strat_test_set = housing.loc[test_index].drop("income_cat", axis=1)

# now working on copy of train set data
housing = strat_train_set.copy()

#seperating features and Lables
housing_lables = housing["median_house_value"].copy() #label
housing = housing.drop('median_house_value', axis =1) #features


#seperating numerical and categorical columns
num_attributes = housing.drop("ocean_proximity", axis = 1).columns.tolist()

cat_attributes=["ocean_proximity"]

#making the pipeline for numerical columns

#for numerical columns
num_pipeline= Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

#for categorical column
cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

#construct the full pipeline
full_pipeline= ColumnTransformer([
    ("num", num_pipeline, num_attributes),    #jo bhi num attributes hai uspr num_pipeline laga do
    ("cat", cat_pipeline, cat_attributes)     #jo bhi cat attributes h uspr cat_pipeline laga do
])

#transforming the data 

housing_prepared = full_pipeline.fit_transform(housing)

print(housing_prepared.shape)

#Traninig the model on various models and listing rmse

# 1)Linear regression model
lin_reg= LinearRegression()
lin_reg.fit(housing_prepared , housing_lables)
lin_preds = lin_reg.predict(housing_prepared)  #predictions 
#lin_rmse = root_mean_squared_error(housing_lables , lin_preds)
lin_rmse=-cross_val_score(lin_reg, housing_prepared, housing_lables, scoring="neg_root_mean_squared_error", cv = 10)
#print(f"The root mean sq error for linear regression is {lin_rmse}")
print("Linear regression\n",pd.Series(lin_rmse).describe(),"\n")

# 2)decision tree model
dec_reg= DecisionTreeRegressor()
dec_reg.fit(housing_prepared , housing_lables)
dec_preds = dec_reg.predict(housing_prepared)  #predictions 
#dec_rmse = root_mean_squared_error(housing_lables , dec_preds)
dec_rmse = -cross_val_score(dec_reg, housing_prepared, housing_lables, scoring="neg_root_mean_squared_error", cv = 10)
#print(f"The root mean sq error for decision tree model is {dec_rmse}")
print("Decision tree\n",pd.Series(dec_rmse).describe(),"\n")


# 3) random forest regressor model
random_forest_reg= RandomForestRegressor()
random_forest_reg.fit(housing_prepared , housing_lables)
random_forest_preds = random_forest_reg.predict(housing_prepared)  #predictions 
# = root_mean_squared_error(housing_lables , lin_preds)
random_forest_rmse =-cross_val_score(random_forest_reg, housing_prepared, housing_lables, scoring="neg_root_mean_squared_error", cv = 10)
#print(f"The root mean sq error for Random forest  is {random_forest_rmse}") 
print("Random forest \n",pd.Series(random_forest_rmse).describe())

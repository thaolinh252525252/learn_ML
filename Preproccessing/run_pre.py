import pandas as pd
# from ydata_profiling import ProfileReport
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error, root_mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from lazypredict.Supervised import LazyRegressor

path = "/mnt/e/ML/Datasets-20250715T040457Z-1-001/Datasets/StudentScore.xls"
data = pd.read_csv(path)

target = "math score"

# profile = ProfileReport(data, tilte="",explorative=True)
# profile.to_file("score.html")

# print(data[["math score", "reading score", "writing score"]].corr())
x = data.drop(target, axis=1)
y = data[target]

x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=100)

num_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")), #Xu ly du lieu bi khuyet
    ("scaler", StandardScaler()),
])
#Thu transform voi du lieu reading score va writing score
# x_train[["reading score", "writing score"]] = num_transformer.fit_transform(x_train[["reading score", "writing score"]])

# for i,j in zip(x_train[["reading score", "writing score"]].values, proccessed_data):
#     print("before {}. After {}".format(i,j))


#du lieu dang ordinal
# print(data["parental level of education"].unique())
education_order = ['some high school','high school', 'some college', "associate's degree", 
                   "bachelor's degree", "master's degree"]

#kieu boolean chuyen sang ordinal
gender_ord = data["gender"].unique()
lunch_ord = data["lunch"].unique()
test_ord = data["test preparation course"].unique()
ord_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ordinal", OrdinalEncoder(categories=[education_order, gender_ord, lunch_ord, test_ord])),
])


nom_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(sparse_output=False)),
])
#dung cai này khá phiền phức -> thay vào đó sử dụng ColumnTransformer
# proccessed_data = num_transformer.fit_transform(x_train[["reading score", "writing score"]])

# proccessed_data = ord_transformer.fit_transform(x_train[["parental level of education",
#                                                          "gender", "lunch", "test preparation course"]])

# proccessed_data = ord_transformer.fit_transform(x_train[["parental level of education"]])

# proccessed_data = nom_transformer.fit_transform(x_train[["race/ethnicity"]])
# for i,j in zip(
#     x_train[["parental level of education","gender", "lunch", "test preparation course"]].values, proccessed_data):
#     print("before {}. After {}".format(i,j))

preprocessor = ColumnTransformer(transformers =[
    ("num_features", num_transformer, ["reading score", "writing score"]),
    ("ord_features", ord_transformer, ["parental level of education","gender", "lunch", "test preparation course"]),
    ("nom_features", nom_transformer, ["race/ethnicity"]),
])

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor())
])

#thuc hien GridSearchCV
params = {
    "regressor__n_estimators": [50,100,200],
    "regressor__criterion": ["squared_error", "absolute_error","poisson"],
    "regressor__max_depth": [None, 2, 5],
    "regressor__min_samples_split": [2, 5, 10],
    "preprocessor__num_features__imputer__strategy" : ["mean", "median"]
}

# model = GridSearchCV(model, param_grid=params, scoring="r2",cv=6, verbose=2, n_jobs=6)
# model = RandomizedSearchCV(model, param_distributions=params,n_iter=20, scoring="r2",cv=6, verbose=2, n_jobs=6)

# model.fit(x_train, y_train)
# y_predict = model.predict(x_test)

# # for i, j in zip(y_test, y_predict):
# #     print("label : {} . predict {}".format(i,j))
# print(model.best_params_)
# print(model.best_score_)
# print("MAE {}".format(mean_absolute_error(y_test,y_predict)))
# print("MSE {}".format(mean_squared_error(y_test,y_predict)))
# print("R2 {}".format(r2_score(y_test,y_predict)))

clf = LazyRegressor(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(x_train, x_test, y_train, y_test)
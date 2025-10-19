import pandas as pd
from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
#tim kiem top mo hinh chay tot nhat:
from lazypredict.Supervised import LazyClassifier
#luu, load mo hinh
import pickle
# ("/mnt/e/ML/Datasets-20250715T040457Z-1-001/Datasets/diabetes.csv")
data = pd.read_csv("/mnt/e/ML/Datasets-20250715T040457Z-1-001/Datasets/diabetes.csv")
# profile = ProfileReport(data, title="diabetes", explorative=True)
# profile.to_file("report.html")

target = "Outcome"
x = data.drop(target, axis=1)
y = data[target]

#chia du lieu
x_train, x_test, y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=100)
#chuan hoa du lieu
scaler = StandardScaler()
scaler.fit_transform(x_train)
scaler.fit(x_test)
#huan luyen mo hinh

# model = RandomForestClassifier(n_estimators=100, criterion="entropy", random_state=100)

# # for i, j in zip(pred, y_test.values):
# #     print("pred: {} - label: {}".format(i,j))


#tim ra gia tri co mo hinh tot nhat
params = {
    "n_estimators": [50,100,200],
    "criterion": ["gini", "entropy","log_loss"],
    "max_depth": [0, 2, 5,10],
    "min_samples_split": [2, 5]
}
# model = GridSearchCV(RandomForestClassifier(random_state=100), param_grid=params, scoring='recall', cv=6, verbose=2, n_jobs=6)
# model.fit(x_train, y_train)
# pred= model.predict(x_test)
# print(model.best_params_)
# print(model.best_score_)
# print(classification_report(y_test, y_pred=pred))
clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
models, predictions = clf.fit(x_train, x_test, y_train, y_test)

print(models)

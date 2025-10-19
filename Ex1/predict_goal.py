import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from ydata_profiling import ProfileReport
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier
from sklearn.metrics import classification_report
from lazypredict.Supervised import LazyClassifier
from sklearn.svm import SVC
data = pd.read_csv("/mnt/e/ML/Datasets-20250715T040457Z-1-001/Datasets/csgo.csv")
print(data)
#danh gia
# profile = ProfileReport(data, title="csgo",explorative=True)
# profile.to_file("csgo_report.html")

target = "result"
drop_cols = ["map","year", "date", "wait_time_s", "match_time_s", "team_a_rounds","team_b_rounds"]
x = data.drop([target] + drop_cols, axis=1)
y = data[target]

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2, random_state=100)

# scaler = StandardScaler()
# scaler.fit_transform(x_train)
# scaler.fit(x_test)


# model = BaggingClassifier(estimator=SVC(),n_estimators=10,  random_state=100)
model = RandomForestClassifier(n_estimators=100, criterion="entropy", class_weight="balanced",  random_state=100)
model.fit(x_train, y_train)
pred = model.predict(x_test)
print(classification_report(y_test,y_pred=pred ))

# for i,j in zip(pred, y_test.values):
#     print("pred {} - label - {}".format(i,j))

# clf = LazyClassifier(verbose=0, ignore_warnings=True, custom_metric=None)
# models, predictions = clf.fit(x_train, x_test, y_train, y_test)
# print(models)






#Final Model Feature Importance

seed = 67

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')




pd.set_option('display.max_rows', None)


#LOAD AND PREP DATAFRAMES

dropTies = True
dropFirstMoves = True
numMoves = 10

df_train = pd.read_csv(r"C:\Users\akbas\Desktop\MATH 495\Chess Analysis\Dataframes\FinalModelTrain.csv")
df_test = pd.read_csv(r"C:\Users\akbas\Desktop\MATH 495\Chess Analysis\Dataframes\FinalModelTest.csv")


if dropTies == True:
    df_train = df_train[df_train['Winner'] != 0].reset_index(drop=True)
    df_test = df_test[df_test['Winner'] != 0].reset_index(drop=True)
if dropFirstMoves == True:
    df_train = df_train[df_train['Position No'] > numMoves].reset_index(drop=True)
    df_test = df_test[df_test['Position No'] > numMoves].reset_index(drop = True)

df_test = df_test.groupby('Game No').sample(n=1, random_state=seed).reset_index(drop=True)


X_train = df_train.drop(columns=['Game No', 'Total Positions', 'Board Vector', 'Winner'])
y_train = df_train['Winner']

X_test = df_test.drop(columns=['Game No', 'Total Positions', 'Board Vector', 'Winner'])
y_test = df_test['Winner']



feature_names = X_train.columns






#FEATURE ANALYSIS 

clf = RandomForestClassifier(n_estimators=300, max_depth = 10, max_features = "sqrt", min_samples_leaf = 5, random_state=seed)
clf.fit(X_train, y_train)
#

#ACCURACY
y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy:.2f}")
print("\nClassification Report:\n", classification_rep)

#AUC
proba = clf.predict_proba(X_test)[:, 1]    # probability of class 1 (white win)
auc = roc_auc_score(y_test, proba)
print(f"AUC: {auc:.3f}")


#GINI IMPORTANCE
importances = clf.feature_importances_
feature_imp_df = pd.DataFrame({'Feature': feature_names, 'Gini Importance': importances}).sort_values(
    'Gini Importance', ascending=False)
print(feature_imp_df)


#MEAN DECREASE IN ACCURACY
importances = []
initial_accuracy = accuracy_score(y_test, clf.predict(X_test))
for i in range(X_test.shape[1]):
    X_test_copy = X_test.copy()
    X_test_copy.iloc[:, i] = np.random.permutation(X_test_copy.iloc[:, i].values)
    shuff_accuracy = accuracy_score(y_test, clf.predict(X_test_copy))
    importances.append(initial_accuracy - shuff_accuracy)

accuracy_df = pd.DataFrame({'Feature': feature_names, 'Decrease in Accuracy': importances}).sort_values(
    'Decrease in Accuracy', ascending=False)
print(accuracy_df)



#PERMUTATION FEATURE IMPORTANCE
result = permutation_importance(
    clf, X_test, y_test, n_repeats=10, random_state=0, n_jobs=-1)
perm_imp_df = pd.DataFrame({'Feature': feature_names, 'Permutation Importance': result.importances_mean}).sort_values(
    'Permutation Importance', ascending=False)
print(perm_imp_df)

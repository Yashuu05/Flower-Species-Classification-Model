# **Classification Model**

Step1 : Load Dataset
"""

import pandas as pd
dataset = pd.read_csv("/content/IRIS.csv")
print("dataset loaded successfully!")

""" step 2: Explore and analyse Dataset"""

print("first 3 rows:")
print(dataset.head(3))
print("\nlast 3 rows:")
print(dataset.tail(3))
print("\nrows-columns:")
print(dataset.shape)
print("\ntotal rows in a dataset: ")
print(len(dataset))
print("\nany duplicate values each column: ")
print(dataset.duplicated().sum())
print("\nany null values in each column: ")
print(dataset.isnull().sum())
print("\ndescription: ")
print(dataset.describe())

# which column has duplicate values?
print("which column has duplicate values?")
for cols in dataset.columns:
  if dataset[cols].duplicated().any():
    print(cols)

""" Step 3: Remove Duplicate Values
- since duplicate values exist which counts 3, remove them.
"""

# remove duplicate values
dataset.drop_duplicates(inplace=True)
print("after dropping the duplicate values: ")
print(dataset.duplicated().sum())

""" Step 4: Prepare feature and lable dataset"""

# output dataset
y = dataset['species']
# input dataset
x = dataset[['sepal_length','sepal_width','petal_length','petal_width']]
print('x: ')
print(x.head(3))
print('y: ')
print(y.head(3))

""" Step 5: Split dataset"""

from sklearn.model_selection import train_test_split

train_x, test_x, train_y, test_y = train_test_split(x, y, test_size=0.2, random_state=0)
print(f"size of train datasets:\nX_train: {len(train_x)} | y_train: {len(train_y)}")

""" Step 6: Define Models
- I will use four different classification algorithms and calculate the accuracy.
- The model having highest accuracy, will be chosen for use.
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report

# RANDOM FOREST
random_forest_model = RandomForestClassifier(n_estimators=100, random_state=0)

# dECISION TREE
Descsion_tree_model = DecisionTreeClassifier(random_state=0)

# SUPPORT VECTORE MACHINE
svm_model = SVC(random_state=0)

# xGBOOST MODEL
xgb_model = XGBClassifier()

""" Step 7: create function to calculate accuracy of each model"""

def calculate_accuracy(model, train_x, train_y, test_x, test_y):
  # fit the model
  model.fit(train_x, train_y)
  # make predictions
  predictions = model.predict(test_x)
  # calculate accuracy
  accuracy = accuracy_score(test_y, predictions)
  return accuracy

""" Step 8: calculate accuracy of each model"""

from sklearn.preprocessing import LabelEncoder

list_of_models = [random_forest_model, Descsion_tree_model, svm_model, xgb_model]

# Encode the target variable
le = LabelEncoder()
train_y_encoded = le.fit_transform(train_y)
test_y_encoded = le.transform(test_y)


for model in list_of_models:
  final_accuracy = calculate_accuracy(model, train_x, train_y_encoded, test_x, test_y_encoded)
  print(f"{model}: {final_accuracy}")

""" Step 9: Select your best model
- here I will use Decision Tree, as it has highest accuracy (100%).
- Note: SVM also have same accuracy as Decision Tree, its your choice to choose between those.
"""

final_model = DecisionTreeClassifier(random_state=0)
final_model.fit(train_x, train_y_encoded)

pred = final_model.predict(test_x)
acc = accuracy_score(test_y_encoded, pred)
print(f"accuracy of model : {acc}")

""" Step 10: Model Explainabilty
- Determine what features model think is most important
"""

import eli5
from eli5.sklearn import PermutationImportance
pm = PermutationImportance(final_model, random_state=0, ).fit(train_x, train_y_encoded)

eli5.show_weights(pm, feature_names = test_x.columns.tolist())

""" Step 11: Cross-validation"""

from sklearn.model_selection import cross_val_score

scores = cross_val_score(final_model, x, le.fit_transform(y), cv=5, scoring='accuracy')
print("Cross-validation scores:", scores)
print(f"Mean accuracy: {scores.mean():.3f} | Scores: {scores}")

""" Step 12: Save Model"""

import joblib
joblib.dump(final_model, "species_model.pkl")
print("model saved successfully.")

""" Step 13: Load model"""

# load model
my_model = joblib.load("species_model.pkl")
print("model loaded !")

""" Step 14: create function to predict species"""

def predict_species(sepal_length, sepal_width, petal_length, petal_width):
  input_values = pd.DataFrame({
      'sepal_length':[sepal_length],
      'sepal_width':[sepal_width],
      'petal_length':[petal_length],
      'petal_width':[petal_width]
  })

  predicted_species = my_model.predict(input_values)
  species_name = le.inverse_transform(predicted_species)
  return species_name[0]

"""# Step 15: Use model to predict the spcecies"""

result = predict_species(6.1, 2.9, 4.7, 1.4)
print(f"species is {result}")

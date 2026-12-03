import pandas as pd
import sklearn

sklearn.__version__

df = pd.read_csv("test .csv", encoding="latin1")
df.head()

"""Checking for missing values"""

df.isnull().sum()

df.dropna(inplace=True)
df.isnull().sum()

df.describe()

"""**Preparing the Data for Training**
X contains review texts, while y contains the sentiment labels. 70% is used for training and 30% for testing.


"""

from sklearn.model_selection import train_test_split
x = df['text']
y = df['sentiment']
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

y_test

y_train

"""## Creating and Training the Model ##"""

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# df = df.dropna(subset=['text', 'sentiment'])

text_clf = Pipeline([
    ('tfidf', TfidfVectorizer()),
    ('clf', LinearSVC())
])

text_clf.fit(x_train, y_train)

"""# Evaluating the Model"""

predictions = text_clf.predict(x_test)
from sklearn.metrics import confusion_matrix, classification_report
print(classification_report (y_test, predictions))

"""# Visualising the Confusion Matrix"""

cm = confusion_matrix(y_test, predictions)

from sklearn.metrics import ConfusionMatrixDisplay

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=text_clf.classes_)
disp.plot()

"""# Making Predictions with the Model
Using new, unseen data
"""

text_clf.predict(["Today is a good day"])

import pickle
with open("sentiment_model.pkl", "wb") as file:
  pickle.dump(text_clf, file)
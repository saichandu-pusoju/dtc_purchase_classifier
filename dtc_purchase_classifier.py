import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score

# 1) Load data ---------------------------------------------------------------
# Expected columns in Purchase_Logistic.csv:
# userId, gender, age, estimatedSalary, purchased
df = pd.read_csv('Purchase_Logistic.csv')

# Optional: encode gender if present as text
if 'gender' in df.columns and df['gender'].dtype == object:
    df['gender'] = df['gender'].str.strip().str.lower().map({'male': 1, 'm': 1, 'female': 0, 'f': 0}).fillna(0).astype(int)

# 2) Feature/target selection ------------------------------------------------
# Use Age and Estimated Salary as predictors; target is purchased
X = df[['age', 'estimatedSalary']]
y = df['purchased']

# 3) Train/test split --------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0, stratify=y)

# 4) Train Decision Tree -----------------------------------------------------
clf = DecisionTreeClassifier(random_state=25, max_depth=3)
clf.fit(X_train, y_train)

# 5) Predict & evaluate ------------------------------------------------------
y_pred = clf.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
acc = accuracy_score(y_test, y_pred)

print('Confusion matrix:\n', cm, '\n')
print(f'Accuracy score of DTC: {acc*100:.2f}%\n')

# 6) Visualize: decision tree -----------------------------------------------
plt.figure(figsize=(10, 6))
plot_tree(
    decision_tree=clf,
    feature_names=['Age', 'Salary'],
    class_names=['No', 'Yes'],
    filled=True,
    rounded=True,
    precision=2
)
plt.title('Decision Tree for Purchase Prediction')
plt.tight_layout()
plt.show()

# 7) Visualize: confusion matrix --------------------------------------------
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()

# 8) Export human-readable rules --------------------------------------------
rules = export_text(clf, feature_names=['Age', 'Salary'])
print(rules)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    roc_auc_score,
    roc_curve
)
import warnings
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
warnings.filterwarnings('ignore')

# -----------------------------
# 1. Load and Clean Data
# -----------------------------
train = pd.read_csv("train_data_v2.csv")
test = pd.read_csv("test_data_v2.csv")

# Optional: Depending on data, you might want imputation instead of dropping all NA rows
train.dropna(inplace=True)
train.drop_duplicates(inplace=True)

# -----------------------------
# 2. Feature Engineering
# -----------------------------
train['Total_Duration'] = (
    train['HomePage_Duration'] +
    train['LandingPage_Duration'] +
    train['ProductDescriptionPage_Duration']
)

train['Total_Pages'] = (
    train['HomePage'] +
    train['LandingPage'] +
    train['ProductDescriptionPage']
)

train['Avg_Session_Duration'] = train['Total_Duration'] / train['Total_Pages'].replace(0, np.nan)
train['Avg_Session_Duration'] = train['Avg_Session_Duration'].fillna(0)

train['Pages_per_Session'] = train['Total_Pages']
train['ProductTime_ProductsViewed'] = train['ProductDescriptionPage_Duration'] * train['ProductDescriptionPage']

# -----------------------------
# 3. Feature Selection
# -----------------------------
numerical_features = [
    'HomePage', 'HomePage_Duration', 'LandingPage', 'LandingPage_Duration',
    'ProductDescriptionPage', 'ProductDescriptionPage_Duration',
    'GoogleMetric:Bounce Rates', 'GoogleMetric:Exit Rates',
    'GoogleMetric:Page Values', 'SeasonalPurchase', 'OS', 'SearchEngine',
    'Zone', 'Type of Traffic', 'WeekendPurchase',
    'Total_Duration', 'Total_Pages', 'Avg_Session_Duration',
    'Pages_per_Session', 'ProductTime_ProductsViewed'
]

categorical_features = [
    'Month_SeasonalPurchase', 'CustomerType', 'Gender', 'Cookies Setting',
    'Education', 'Marital Status'
]

# Drop highly correlated numerical features (threshold > 0.9)
corr_matrix = train[numerical_features].corr().abs()
upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
to_drop = [col for col in upper.columns if any(upper[col] > 0.9)]
train.drop(columns=to_drop, inplace=True)
num_features = [f for f in numerical_features if f not in to_drop]

# -----------------------------
# 4. Preprocessing Pipeline
# -----------------------------
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='first', handle_unknown='ignore')

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, num_features),
    ('cat', categorical_transformer, categorical_features)
])

# -----------------------------
# 5. Train-Test Split
# -----------------------------
X = train.drop('Made_Purchase', axis=1)
y = train['Made_Purchase']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# -----------------------------
# 6. Define Model Evaluation Utility
# -----------------------------
model_results = {}

def evaluate_model(name, model, X_train, X_test, y_train, y_test, plot_roc=True):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc_train = accuracy_score(y_train, model.predict(X_train))
    acc_val = model.best_score_  # GridSearchCV cross-validation mean score
    acc_test = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_proba)

    model_results[name] = {
        'Training Accuracy': acc_train,
        'Validation Accuracy': acc_val,
        'Test Accuracy': acc_test,
        'ROC AUC': roc
    }

    print(f"\n{name} Results:")
    print(f"  Training Accuracy:  {acc_train:.4f}")
    print(f"  Validation Accuracy:{acc_val:.4f}")
    print(f"  Test Accuracy:      {acc_test:.4f}")
    print(f"  ROC AUC:            {roc:.4f}")
    print(classification_report(y_test, y_pred))

    if plot_roc:
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc:.2f})')

# -----------------------------
# 7. Logistic Regression
# -----------------------------
from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Utility function to print mean ± std CV score
def print_cv_results(grid, model_name):
    mean_cv = grid.cv_results_['mean_test_score'][grid.best_index_]
    std_cv = grid.cv_results_['std_test_score'][grid.best_index_]
    print(f"{model_name} Cross-Validation Accuracy: {mean_cv:.4f} ± {std_cv:.4f}")

# Logistic Regression
print("Training Logistic Regression with StratifiedKFold CV...")
lr = LogisticRegression(max_iter=1000)
lr_params = {'C': [0.01, 0.1, 1, 10, 100]}
lr_grid = GridSearchCV(lr, lr_params, cv=cv, scoring='accuracy', n_jobs=-1)
lr_grid.fit(X_train_processed, y_train)
print("Best Params:", lr_grid.best_params_)
print_cv_results(lr_grid, "Logistic Regression")
evaluate_model("Logistic Regression", lr_grid, X_train_processed, X_test_processed, y_train, y_test)

# Random Forest
print("\nTraining Random Forest with StratifiedKFold CV...")
rf = RandomForestClassifier(random_state=42)
rf_params = {'n_estimators': [100, 200], 'max_depth': [None, 10, 20], 'min_samples_split': [2, 5]}
rf_grid = GridSearchCV(rf, rf_params, cv=cv, scoring='accuracy', n_jobs=-1)
rf_grid.fit(X_train_processed, y_train)
print("Best Params:", rf_grid.best_params_)
print_cv_results(rf_grid, "Random Forest")
evaluate_model("Random Forest", rf_grid, X_train_processed, X_test_processed, y_train, y_test)

# Decision Tree
print("\nTraining Decision Tree with StratifiedKFold CV...")
dt = DecisionTreeClassifier(random_state=42)
dt_params = {'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10]}
dt_grid = GridSearchCV(dt, dt_params, cv=cv, scoring='accuracy', n_jobs=-1)
dt_grid.fit(X_train_processed, y_train)
print("Best Params:", dt_grid.best_params_)
print_cv_results(dt_grid, "Decision Tree")
evaluate_model("Decision Tree", dt_grid, X_train_processed, X_test_processed, y_train, y_test)

# XGBoost
print("\nTraining XGBoost with StratifiedKFold CV...")
xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_params = {'n_estimators': [100, 200], 'max_depth': [3, 6], 'learning_rate': [0.01, 0.1]}
xgb_grid = GridSearchCV(xgb, xgb_params, cv=cv, scoring='accuracy', n_jobs=-1)
xgb_grid.fit(X_train_processed, y_train)
print("Best Params:", xgb_grid.best_params_)
print_cv_results(xgb_grid, "XGBoost")
evaluate_model("XGBoost", xgb_grid, X_train_processed, X_test_processed, y_train, y_test)

# Neural Network (MLP)
print("\nTraining Neural Network (MLP) with StratifiedKFold CV...")
mlp = MLPClassifier(max_iter=500, random_state=42)
mlp_params = {'hidden_layer_sizes': [(50,), (100,), (100, 50)], 'alpha': [0.0001, 0.001]}
mlp_grid = GridSearchCV(mlp, mlp_params, cv=cv, scoring='accuracy', n_jobs=-1)
mlp_grid.fit(X_train_processed, y_train)
print("Best Params:", mlp_grid.best_params_)
print_cv_results(mlp_grid, "Neural Network")
evaluate_model("Neural Network", mlp_grid, X_train_processed, X_test_processed, y_train, y_test)

# -----------------------------
# 12. ROC Curve Comparison
# -----------------------------
plt.figure(figsize=(10, 7))
evaluate_model("Logistic Regression", lr_grid, X_train_processed, X_test_processed, y_train, y_test, plot_roc=True)
evaluate_model("Random Forest", rf_grid, X_train_processed, X_test_processed, y_train, y_test, plot_roc=True)
evaluate_model("Decision Tree", dt_grid, X_train_processed, X_test_processed, y_train, y_test, plot_roc=True)
evaluate_model("XGBoost", xgb_grid, X_train_processed, X_test_processed, y_train, y_test, plot_roc=True)
evaluate_model("Neural Network", mlp_grid, X_train_processed, X_test_processed, y_train, y_test, plot_roc=True)

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line for random guess
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend()
plt.grid()
plt.show()

# -----------------------------
# 13. Compare All Models
# -----------------------------
results_df = pd.DataFrame(model_results).T

results_df[['Training Accuracy', 'Validation Accuracy', 'Test Accuracy']].plot(
    kind='bar', figsize=(12, 6), ylim=(0, 1), rot=45
)
plt.title('Training, Validation, and Test Accuracies by Model')
plt.ylabel('Accuracy')
plt.grid(True)
plt.tight_layout()
plt.legend(loc='lower right')
plt.show()


print("All model training and evaluation complete.")

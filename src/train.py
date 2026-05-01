#train
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def train_model(model, X, y):
    """
    Train model with SMOTE handling
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Handle imbalance
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    model.fit(X_train_res, y_train_res)

    return model, X_test, y_test
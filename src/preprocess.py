import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from src.data_loader import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET_COL

def get_preprocessor():
    """
    Constructs a ColumnTransformer that applies:
      - StandardScaler to numerical columns
      - OneHotEncoder to categorical columns (handle_unknown='ignore')
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_data(df, test_size=0.2, random_state=42):
    """
    Splits DataFrame into train and test sets with stratification on target.
    """
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    return X_train, X_test, y_train, y_test

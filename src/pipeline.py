import kagglehub
from kagglehub import KaggleDatasetAdapter
import polars as pl
import numpy as np
import time

# Setting the file path of lending club two dataset
dataset_handle = "jeandedieunyandwi/lending-club-dataset"
file_path = "lending_club_loan_two.csv"

vars = ['loan_amnt','term','int_rate','grade','home_ownership','annual_inc','loan_status','dti','emp_length','installment'
        ,'revol_util','revol_bal']


#encode Grades
grade_map = {'A':1, 'B':2,'C':3,'D':4,'E':5,'F':6,'G':7}

def load_data(handle=dataset_handle, file_path=file_path):
    """Load the Lending Club CSV from Kaggle as a pandas DataFrame."""
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        handle,
        file_path,
    )
    return df

def select_covert(df):
    """Converts features into polars."""
    df_pl = pl.from_pandas(df)
    return df_pl

def extract_number(df,cols,suffix='_num'):
    "Pulls integer from features with text, as Float64."
    return df.with_columns(
        pl.col(c)
            .str.extract(r'(\d+)')
            .cast(pl.Float64)
            .alias(f"{c}{suffix}")
        for c in cols
    )
    
def encode_ordinal(df, col, mapping):
    """Map ordered categories to integers."""
    return df.with_columns(
        pl.col(col).replace_strict(mapping, return_dtype=pl.Int8).alias(f"{col}_encoded")
    )

def encode_onehot(df, col):
    """One 0/1 column per category."""
    return df.to_dummies(columns=[col], drop_first=True)

def add_ratios(df,col1,col2):
    """Create ration funtions, where col1 is the numerator and col2 is denominator"""
    df.with_columns(
        pl.when(pl.col(col2) == 0)
        .then(None)
        .otherwise(pl.col(col1) / pl.col(col2))
        .alias(f"{col1}_to_{col2}")
    )


def impute_nulls(df,cols,value=-99999):
    """Fill nulls in the given columns with a fixed value."""
    return df.with_columns(
        pl.col(c.fill_null(value))
        for c in cols
    )


def missing_ind(df, cols):
    """Add a 0/1 missing flag per column, fill nulls with column mean."""
    return df.with_columns(
        *[pl.col(c).is_null().cast(pl.Int8).alias(f"{c}_missing") for c in cols],
        *[pl.col(c).fill_null(pl.col(c).mean()) for c in cols],
    )

def add_target(df):
    """Converting loan status into target variable (default_flag)"""
    return df.with_columns(
        pl.col('loan_status')
        .map_elements(lambda x: 1 if x == 'Charged Off' else 0, return_dtype=pl.Int8)
        .alias('default_flag')
    )


def winsorise(df,col,lower_pct,higher_pct):
    """Removing outliers from numerical features."""
    arr = df[col].to_numpy()
    low = np.percentile(arr, lower_pct)
    high = np.percentile(arr, higher_pct)
    arr_clipped = np.clip(arr, low, high)
    df = df.with_columns(
        pl.Series(f"{col}_v2", arr_clipped)
    )
    return df

def standardise(df,col, sentinel=-99999):
    """This function is used to standardise features.
    
    Input: Columns of feature (keeps imputed missings as -99999)
    Returns: Standarised feature, if std = 0 then replace with zeros"""
    arr = df[col].to_numpy()
    mask = arr != sentinel
    mean, std = arr[mask].mean(), arr[mask].std()
    z = (arr - mean) / std if std > 0 else np.zeros_like(arr)
    return df.with_columns(
        pl.Series(f'{col}_scaled', z)
    )

def run_pipeline():

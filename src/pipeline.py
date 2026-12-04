import kagglehub
from kagglehub import KaggleDatasetAdapter
import polars as pl
import numpy as np

# Setting the file path of lending club two dataset
DATASET_HANDLE = "jeandedieunyandwi/lending-club-dataset"
FILE_PATH = "lending_club_loan_two.csv"

VAR_LIST = ['loan_amnt','term','int_rate','grade','home_ownership','annual_inc','loan_status','dti','emp_length','installment'
        ,'revol_util','revol_bal']

#encode Grades
GRADE_MAP = {'A':1, 'B':2,'C':3,'D':4,'E':5,'F':6,'G':7}

NUMERIC_VARS = ["annual_inc","dti","loan_to_inc","installments_to_inc","credit_utilisation"
                ,"emp_length_num","revol_util"]

NULL_NUMERIC_VARS = ["emp_length_num", "credit_utilisation", "revol_util", "loan_to_inc", "installments_to_inc"]

WINSORISE_VARS = ["annual_inc","dti","loan_to_inc","installments_to_inc","credit_utilisation"]


def load_data(handle=dataset_handle, file_path=file_path):
    """Load the Lending Club CSV from Kaggle as a pandas DataFrame."""
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        handle,
        file_path,
    )
    return df

def select_convert(df):
    """Converts features into polars."""
    df_pl = pl.from_pandas(df[var_list])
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

def group_rare(df, col, values, new_value):
    """Groups rare values together under new value, used prior to encode_onehot if required."""
    return df.with_columns(pl.col(col).replace(values,new_value))

def encode_onehot(df, col, baseline):
    """One 0/1 column per category. Baseline dropped."""
    return df.to_dummies(columns=[col]).drop(f'{col}_{baseline}')

    
def add_ratios(df):
    """Create ratio functions, already specified from eda"""
    return df.with_columns(
        pl.when(pl.col('annual_inc') == 0)
        .then(None)
        .otherwise(pl.col('loan_amnt') / pl.col('annual_inc'))
        .alias('loan_to_inc')

        ,pl.when(pl.col('annual_inc') == 0)
        .then(None)
        .otherwise(pl.col('installment') / (pl.col('annual_inc') /12) )
        .alias('installments_to_inc')

        ,pl.when(pl.col('revol_util').is_null() | (pl.col('revol_util') == 0))
        .then(None)
        .otherwise(pl.col('revol_bal') / pl.col('revol_util'))
        .alias('credit_utilisation')
    )
    

def impute_nulls(df,cols,value=-99999):
    """Fill nulls in the given columns with a fixed value."""
    return df.with_columns(
        pl.col(c).fill_null(value)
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

def standardise(df,col):
    """This function is used to standardise features.
    
    Input: Columns of feature
    Returns: Standardised feature, raises ValueError if std = 0 or NaN"""
    arr = df[col].to_numpy()
    mean, std = arr.mean(), arr.std()
    if not std > 0: 
        raise ValueError(f"{col}: std is {std}, so the column is constant or contains NaN")
    z = (arr - mean)
    return df.with_columns(
        pl.Series(f'{col}_scaled', z)
    )

def run_pipeline():
    """Load raw data and return the model-ready Polars df."""
    df = load_data()
    df = select_convert(df)
    df = extract_number(df, ["emp_length","term"])
    df = encode_ordinal(df, "grade", grade_map)
    df = group_rare(df,"home_ownership", ["NONE", "ANY"], "OTHER")
    df = encode_onehot(df, "home_ownership","MORTGAGE")
    df = add_ratios(df)
    df = add_target(df)

    df = missing_ind(df,null_numeric_vars)

    for col in winsorise_vars:
        df = winsorise(df, col, 1, 99)

    scaled_vars = [f"{c}_v2" for c in winsorise_vars] + ["emp_length_num","revol_util"]

    for col in scaled_vars:
        df = standardise(df,col)

    return df
"""
Shared preprocessing utilities.

Author: Project ARGUS
"""

from sklearn.preprocessing import LabelEncoder
import pandas as pd


def clean_dataframe(df: pd.DataFrame):

    df = df.copy()

    # Remove duplicate rows
    df = df.drop_duplicates()

    # Remove duplicate columns
    df = df.loc[:, ~df.columns.duplicated()]

    # Fill missing values
    for col in df.columns:

        if df[col].dtype == "object":

            df[col] = df[col].fillna("Unknown")

        else:

            df[col] = df[col].fillna(df[col].median())

    return df


def encode_dataframe(df):

    df = df.copy()

    encoders = {}

    for col in df.columns:

        if df[col].dtype == "object":

            encoder = LabelEncoder()

            df[col] = encoder.fit_transform(df[col].astype(str))

            encoders[col] = encoder

    return df, encoders

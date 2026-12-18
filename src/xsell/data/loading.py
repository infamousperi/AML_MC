from pathlib import Path

import numpy as np
import pandas as pd

from xsell.config import RAW_DATA_DIR
from xsell.data.months import to_month_id

ACCOUNT_FREQUENCY = {
    "POPLATEK MESICNE": "monthly",
    "POPLATEK TYDNE": "weekly",
    "POPLATEK PO OBRATU": "after_transaction",
}
TRANSACTION_DIRECTION = {"PRIJEM": "credit", "VYDAJ": "debit", "VYBER": "debit"}
TRANSACTION_OPERATION = {
    "VYBER KARTOU": "card_withdrawal",
    "VKLAD": "cash_deposit",
    "PREVOD Z UCTU": "incoming_transfer",
    "VYBER": "cash_withdrawal",
    "PREVOD NA UCET": "outgoing_transfer",
}
TRANSACTION_PURPOSE = {
    "POJISTNE": "insurance",
    "SLUZBY": "statement_fee",
    "UROK": "interest",
    "SANKC. UROK": "sanction_interest",
    "SIPO": "household",
    "DUCHOD": "pension",
    "UVER": "loan_payment",
}
DISTRICT_COLUMNS = {
    "A1": "district_id",
    "A2": "district_name",
    "A3": "region",
    "A4": "inhabitants",
    "A10": "urban_ratio",
    "A11": "average_salary",
    "A12": "unemployment_1995",
    "A13": "unemployment_1996",
    "A14": "entrepreneurs_per_1000",
    "A15": "crimes_1995",
    "A16": "crimes_1996",
}


def read_raw_table(name: str, data_dir: Path = RAW_DATA_DIR, **kwargs) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv", sep=";", low_memory=False, **kwargs)


def parse_yymmdd(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values.astype(str).str[:6], format="%y%m%d")


def decode_birth_number(birth_number: pd.Series) -> pd.DataFrame:
    digits = birth_number.astype(str).str.zfill(6)
    encoded_month = digits.str[2:4].astype(int)
    is_female = encoded_month > 50
    birth_date = pd.to_datetime(
        pd.DataFrame(
            {
                "year": 1900 + digits.str[:2].astype(int),
                "month": encoded_month - 50 * is_female,
                "day": digits.str[4:].astype(int),
            }
        )
    )
    return pd.DataFrame({"sex": np.where(is_female, "F", "M"), "birth_date": birth_date})


def load_accounts(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    accounts = read_raw_table("account", data_dir)
    opened = parse_yymmdd(accounts["date"])
    return accounts.drop(columns="date").assign(
        frequency=accounts["frequency"].map(ACCOUNT_FREQUENCY),
        opened=opened,
        open_month=to_month_id(opened),
    )


def load_cards(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    cards = read_raw_table("card", data_dir)
    issued = parse_yymmdd(cards["issued"])
    return cards.assign(issued=issued, issue_month=to_month_id(issued))


def load_clients(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    clients = read_raw_table("client", data_dir)
    return pd.concat([clients.drop(columns="birth_number"), decode_birth_number(clients["birth_number"])], axis=1)


def load_dispositions(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    return read_raw_table("disp", data_dir).assign(type=lambda df: df["type"].str.lower())


def load_districts(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    districts = read_raw_table("district", data_dir)[list(DISTRICT_COLUMNS)].rename(columns=DISTRICT_COLUMNS)
    numeric_columns = districts.columns.drop(["district_id", "district_name", "region"])
    districts[numeric_columns] = districts[numeric_columns].apply(pd.to_numeric, errors="coerce")
    return districts


def load_loans(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    loans = read_raw_table("loan", data_dir)
    granted = parse_yymmdd(loans["date"])
    return loans.drop(columns=["date", "status"]).assign(granted=granted, granted_month=to_month_id(granted))


def load_transactions(data_dir: Path = RAW_DATA_DIR) -> pd.DataFrame:
    columns = ["trans_id", "account_id", "date", "type", "operation", "amount", "balance", "k_symbol"]
    transactions = read_raw_table("trans", data_dir, usecols=columns)
    booked = parse_yymmdd(transactions["date"])
    return transactions.drop(columns=["date", "type", "k_symbol"]).assign(
        booked=booked,
        month=to_month_id(booked),
        direction=transactions["type"].map(TRANSACTION_DIRECTION),
        operation=transactions["operation"].map(TRANSACTION_OPERATION),
        purpose=transactions["k_symbol"].str.strip().map(TRANSACTION_PURPOSE),
    )


def load_all_tables(data_dir: Path = RAW_DATA_DIR) -> dict[str, pd.DataFrame]:
    return {
        "accounts": load_accounts(data_dir),
        "cards": load_cards(data_dir),
        "clients": load_clients(data_dir),
        "dispositions": load_dispositions(data_dir),
        "districts": load_districts(data_dir),
        "loans": load_loans(data_dir),
        "transactions": load_transactions(data_dir),
    }

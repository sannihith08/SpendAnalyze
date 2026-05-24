import io
import re
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.express as px
except ImportError:  # App still works with Streamlit charts.
    px = None


MONEY_COLUMNS = ["DEBIT", "CREDIT", "BALANCE"]


CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Grocery": [
        "DMART",
        "RELIANCE FRESH",
        "BIGBASKET",
        "GROFERS",
        "BLINKIT",
        "ZEPTO",
        "INSTAMART",
        "SPENCERS",
        "SUPERMARKET",
        "GROCERY",
        "MORE",
        "MART",
    ],
    "Food & Restaurants": [
        "SWIGGY",
        "ZOMATO",
        "CAFE",
        "RESTAURANT",
        "HOTEL",
        "FOOD",
        "EATS",
        "KFC",
        "DOMINOS",
        "MCDONALD",
        "PIZZA",
    ],
    "Shopping": ["AMAZON", "FLIPKART", "MYNTRA", "AJIO", "MEESHO", "SHOP", "MALL"],
    "Travel": [
        "UBER",
        "OLA",
        "RAPIDO",
        "IRCTC",
        "MAKEMYTRIP",
        "GOIBIBO",
        "AIR INDIA",
        "INDIGO",
        "SPICEJET",
        "HOTEL BOOKING",
    ],
    "Fuel": ["PETROL", "FUEL", "HPCL", "BPCL", "IOCL", "INDIAN OIL"],
    "Entertainment": ["PVR", "INOX", "BOOKMYSHOW", "CINEMA", "MOVIE", "NETFLIX", "HOTSTAR"],
    "Gaming / Betting": ["DREAM11", "MPL", "RUMMY", "POKER", "GAMING", "FANTASY", "BETTING", "CASINO"],
    "Subscriptions": ["SPOTIFY", "YOUTUBE", "APPLE.COM", "MICROSOFT", "PRIME", "ADOBE"],
    "Medical": ["APOLLO", "MEDPLUS", "HOSPITAL", "PHARMA", "CLINIC", "DIAGNOSTIC", "DOCTOR"],
    "Education": ["SCHOOL", "COLLEGE", "TUITION", "COURSE", "UDEMY", "COURSERA", "BYJU"],
    "Rent / Housing": ["RENT", "LANDLORD", "MAINTENANCE", "SOCIETY", "ELECTRICITY", "BESCOM", "MSEB"],
    "Bank Charges": ["GST", "CHARGE", "RETURN", "PENALTY", "ANNUAL FEE", "AMB CHG", "MAB CHARGE"],
    "Loan / EMI": ["EMI", "LOAN", "NACH", "ACH", "ECS", "MANDATE", "BAJAJ", "IDFC"],
    "Credit Card Payment": [
        "CREDIT CARD",
        "CC PAYMENT",
        "CARD PAYMENT",
        "CARDPMT",
        "BILLDESK",
        "CRED ",
        "CRED-",
        "ONECARD",
        "SBI CARD",
        "HDFC CARD",
        "ICICI CARD",
        "AXIS CARD",
    ],
    "Investment": [
        "ZERODHA",
        "GROWW",
        "UPSTOX",
        "ANGEL",
        "ICICI DIRECT",
        "KOTAK SEC",
        "MUTUAL FUND",
        "SIP",
        "NSE",
        "BSE",
        "CDSL",
        "NSDL",
        "STOCK",
        "EQUITY",
    ],
    "Insurance": [
        "INSURANCE",
        "LIC",
        "HDFC ERGO",
        "ICICI LOMBARD",
        "STAR HEALTH",
        "CARE HEALTH",
        "NIVA BUPA",
        "MAX BUPA",
        "TATA AIG",
    ],
}


CHARGE_PATTERNS = {
    "GST on Bank Charges": "GST|CGST|SGST|IGST",
    "ACH/NACH/ECS Return Charge": "ACH DEBIT RETURN CHARGES|NACH RETURN CHARGES|ECS RETURN CHARGES|RETURN CHARGES|BOUNCE CHARGES|MANDATE FAIL",
    "Minimum Balance Charge": "MINIMUM BALANCE|NON MAINTENANCE|MAB CHARGE|AQB CHARGES|AMB CHRG|AMB CHARGE",
    "ATM Charge": "ATM CHARGES|ATM DECLINE|ATM WDL CHG|ATM CASH TXN CHG",
    "SMS Alert Charge": "SMS CHARGE|ALERT CHARGE|SMS ALERT|ALERTS CHARGES",
    "Debit Card Charge": "DEBIT CARD FEE|CARD ANNUAL FEE|CARD CHARGE|DCARD CHG",
    "Cheque Charge": "CHEQUE BOOK|CHQ BOOK|CHEQUE RETURN|CHQ RETURN",
    "IMPS/NEFT/RTGS Charge": "IMPS CHARGE|NEFT CHARGE|RTGS CHARGE|FUND TRANSFER CHARGE",
    "Statement Charge": "STATEMENT CHARGE|EMAIL STATEMENT|DUPLICATE STATEMENT",
    "Loan Penalty": "LATE PAYMENT|PENALTY|OVERDUE|FINANCE CHARGE",
}


PAYMENT_APPS = {
    "Google Pay": "GPAY|GOOGLEPAY|GOOGLE PAY",
    "PhonePe": "PHONEPE|PHONE PE|PHONPE",
    "Paytm": "PAYTM",
    "Amazon Pay": "AMAZON PAY|AMAZONPAY",
    "CRED": "CRED",
    "BHIM": "BHIM",
}


def keyword_pattern(words: Iterable[str]) -> str:
    return "|".join(re.escape(word) for word in words)


def clean_amount(series: pd.Series) -> pd.Series:
    text = (
        series.astype(str)
        .str.replace(",", "", regex=False)
        .str.replace("₹", "", regex=False)
        .str.replace("INR", "", regex=False)
        .str.strip()
        .str.upper()
    )
    negative = text.str.contains(r"\bDR\b|\-$", regex=True, na=False)
    text = text.str.replace("CR", "", regex=False).str.replace("DR", "", regex=False)
    text = text.str.replace(r"[^0-9.\-]", "", regex=True)
    values = pd.to_numeric(text.replace(["", "-", ".", "NAN", "NONE"], "0"), errors="coerce").fillna(0)
    return np.where(negative, values.abs(), values).astype(float)


def parse_statement_dates(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    numeric = pd.to_numeric(series, errors="coerce")
    dates = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    for date_format in ("%d/%m/%y", "%d/%m/%Y", "%d-%m-%y", "%d-%m-%Y"):
        missing = dates.isna()
        if not missing.any():
            break
        dates.loc[missing] = pd.to_datetime(text.loc[missing], format=date_format, errors="coerce")
    excel_serial_mask = numeric.between(20000, 60000) & dates.isna()
    if excel_serial_mask.any():
        dates.loc[excel_serial_mask] = pd.to_datetime(
            numeric.loc[excel_serial_mask], unit="D", origin="1899-12-30", errors="coerce"
        )
    return dates


def read_statement(uploaded_file) -> pd.DataFrame:
    file_name = uploaded_file.name.lower()
    payload = uploaded_file.getvalue()
    head = payload[:16]
    is_ole_xls = head.startswith(b"\xD0\xCF\x11\xE0")
    is_zip_xlsx = head.startswith(b"PK")
    is_html = b"<html" in payload[:500].lower() or b"<table" in payload[:1000].lower()

    if file_name.endswith(".csv") and not is_ole_xls and not is_zip_xlsx:
        try:
            raw = pd.read_csv(io.BytesIO(payload), header=None)
        except UnicodeDecodeError:
            raw = pd.read_csv(io.BytesIO(payload), header=None, encoding="latin1")
    elif file_name.endswith(".xlsx") or is_zip_xlsx:
        raw = pd.read_excel(io.BytesIO(payload), header=None, engine="openpyxl")
    elif file_name.endswith(".xls") or is_ole_xls or is_html:
        try:
            raw = pd.read_excel(io.BytesIO(payload), header=None, engine="xlrd")
        except Exception as excel_error:
            if not is_html:
                raise ValueError(
                    "This looks like a binary .xls file but could not be read. "
                    "Please close the file in Excel and upload again, or save it as .xlsx/.csv."
                ) from excel_error
            html_text = payload.decode("latin1", errors="ignore")
            tables = pd.read_html(io.StringIO(html_text), header=None)
            if not tables:
                raise ValueError("Could not read XLS statement. Install xlrd or export the statement as CSV/XLSX.")
            raw = max(tables, key=len)
    else:
        raise ValueError("Only CSV, XLS, and XLSX files are supported.")

    raw = raw.dropna(how="all").dropna(axis=1, how="all")
    header_row = None

    for i in range(len(raw)):
        row_text = " ".join(raw.iloc[i].astype(str).str.upper().tolist())
        if "DATE" in row_text and "NARRATION" in row_text and "CLOSING BALANCE" in row_text:
            header_row = i
            break

    if header_row is None:
        raise ValueError("Could not find the HDFC transaction header row.")

    df = raw.iloc[header_row + 1 :].copy()
    df.columns = raw.iloc[header_row].astype(str).str.strip().str.upper().tolist()
    df = df.dropna(how="all")
    df.columns = df.columns.astype(str).str.strip().str.upper()
    return df


def standardize_statement(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    column_map = {
        "DATE": "DATE",
        "TRANSACTION DATE": "DATE",
        "NARRATION": "DESCRIPTION",
        "DESCRIPTION": "DESCRIPTION",
        "PARTICULARS": "DESCRIPTION",
        "CHQ./REF.NO.": "REFERENCE_NO",
        "CHQ/REF NO": "REFERENCE_NO",
        "VALUE DT": "VALUE_DATE",
        "VALUE DATE": "VALUE_DATE",
        "WITHDRAWAL AMT.": "DEBIT",
        "WITHDRAWAL AMT": "DEBIT",
        "DEBIT": "DEBIT",
        "DEBIT AMOUNT": "DEBIT",
        "DEPOSIT AMT.": "CREDIT",
        "DEPOSIT AMT": "CREDIT",
        "CREDIT": "CREDIT",
        "CREDIT AMOUNT": "CREDIT",
        "CLOSING BALANCE": "BALANCE",
        "BALANCE": "BALANCE",
    }
    df = df.rename(columns={col: column_map.get(col, col) for col in df.columns})

    for col in ["DATE", "DESCRIPTION", "DEBIT", "CREDIT", "BALANCE"]:
        if col not in df.columns:
            df[col] = 0 if col in MONEY_COLUMNS else ""

    df = df[["DATE", "DESCRIPTION", "DEBIT", "CREDIT", "BALANCE"]]
    df["DATE"] = parse_statement_dates(df["DATE"])
    df["DESCRIPTION"] = df["DESCRIPTION"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()

    for col in MONEY_COLUMNS:
        df[col] = clean_amount(df[col])

    valid_description = ~df["DESCRIPTION"].str.upper().isin(["", "NAN", "NONE", "TOTAL", "********"])
    df = df[
        valid_description
        & df["DATE"].notna()
        & ((df["DEBIT"] > 0) | (df["CREDIT"] > 0) | (df["BALANCE"] > 0))
    ]
    return df.sort_values("DATE").reset_index(drop=True)


def calculate_emi(principal: float, annual_rate: float, tenure_months: int) -> float:
    if principal <= 0 or annual_rate <= 0 or tenure_months <= 0:
        return 0.0
    monthly_rate = annual_rate / 12 / 100
    emi = principal * monthly_rate * (1 + monthly_rate) ** tenure_months / ((1 + monthly_rate) ** tenure_months - 1)
    return round(float(emi), 2)


def extract_merchant(text: str) -> str:
    text = str(text).upper()
    text = re.sub(r"UPI-|IMPS-|NEFT-|RTGS-|POS-|ACH-|NACH-|VPA-|TO |BY ", " ", text)
    words = re.findall(r"[A-Z][A-Z0-9&]{2,}", text)
    stop_words = {"PAYMENT", "TRANSFER", "DEBIT", "CREDIT", "BANK", "HDFC", "INDIAN", "CLEARING"}
    words = [word for word in words if word not in stop_words]
    return " ".join(words[:3]) if words else "UNKNOWN"


def categorize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    desc = df["DESCRIPTION"].astype(str).str.upper()

    df["IS_SALARY"] = desc.str.contains(
        "SALARY|PAYROLL|SAL CREDIT|WAGES|MONTHLY PAY|NEFT.*SAL|IMPS.*SAL|BY SAL",
        na=False,
        regex=True,
    ) & (df["CREDIT"] > 0)
    df["IS_RETURN_CHARGE"] = desc.str.contains(
        CHARGE_PATTERNS["ACH/NACH/ECS Return Charge"], na=False, regex=True
    )
    df["IS_EMI"] = desc.str.contains(
        "EMI|LOAN|NACH|ACH D|ECS|AUTO DEBIT|MANDATE|BAJAJ|IDFC|HDFC LOAN|INDIAN CLEARING",
        na=False,
        regex=True,
    ) & (df["DEBIT"] > 0) & (~df["IS_RETURN_CHARGE"])
    df["IS_BOUNCE"] = desc.str.contains(
        "BOUNCE|RETURN|FAILED|INSUFFICIENT|CHQ RTN|ECS RTN|NACH RTN|ACH DEBIT RETURN|RETURN CHARGES|MANDATE FAIL",
        na=False,
        regex=True,
    )
    df["IS_CREDIT_CARD"] = desc.str.contains(
        keyword_pattern(CATEGORY_KEYWORDS["Credit Card Payment"]), na=False, regex=True
    ) & (df["DEBIT"] > 0)
    df["IS_HIGH_RISK"] = desc.str.contains(
        "BETTING|GAMBLING|CASINO|CRYPTO|FOREX|POKER|RUMMY|BINANCE|WAZIRX",
        na=False,
        regex=True,
    )
    df["IS_AUTO_DEBIT"] = desc.str.contains("ACH D|NACH|ECS|MANDATE|AUTO DEBIT|ACHDR", na=False, regex=True) & (
        df["DEBIT"] > 0
    ) & (~df["IS_RETURN_CHARGE"])
    df["IS_INVESTMENT"] = desc.str.contains(
        keyword_pattern(CATEGORY_KEYWORDS["Investment"]), na=False, regex=True
    ) & (df["DEBIT"] > 0)
    df["IS_HEALTH_INSURANCE"] = desc.str.contains(
        "HEALTH INSURANCE|MEDICLAIM|STAR HEALTH|HDFC ERGO|ICICI LOMBARD|CARE HEALTH|NIVA BUPA|MAX BUPA|ADITYA BIRLA HEALTH|TATA AIG",
        na=False,
        regex=True,
    ) & (df["DEBIT"] > 0)
    df["IS_SUSPECT"] = desc.str.contains(
        "BETTING|GAMBLING|CASINO|RUMMY|POKER|CRYPTO|BINANCE|WAZIRX|FOREX|FRAUD|CHARGEBACK|FAILED|RETURN",
        na=False,
        regex=True,
    )

    df["MERCHANT"] = df["DESCRIPTION"].apply(extract_merchant)
    df["PAYMENT_APP"] = "UNKNOWN"
    for app_name, pattern in PAYMENT_APPS.items():
        df.loc[desc.str.contains(pattern, na=False, regex=True), "PAYMENT_APP"] = app_name

    df["SPEND_CATEGORY"] = "Other"
    for category, keywords in CATEGORY_KEYWORDS.items():
        mask = desc.str.contains(keyword_pattern(keywords), na=False, regex=True) & (df["DEBIT"] > 0)
        df.loc[mask, "SPEND_CATEGORY"] = category

    return df


def analyze_statement(df: pd.DataFrame) -> Tuple[dict, pd.DataFrame, pd.DataFrame]:
    df = categorize_transactions(df)
    df["MONTH"] = df["DATE"].dt.to_period("M").astype(str)
    df["DAY"] = df["DATE"].dt.day

    monthly_summary = (
        df.groupby("MONTH")
        .agg(
            TOTAL_CREDIT=("CREDIT", "sum"),
            TOTAL_DEBIT=("DEBIT", "sum"),
            NET_CASHFLOW=("CREDIT", lambda x: x.sum() - df.loc[x.index, "DEBIT"].sum()),
            AVG_BALANCE=("BALANCE", "mean"),
            MIN_BALANCE=("BALANCE", "min"),
            SALARY_CREDIT=("CREDIT", lambda x: x[df.loc[x.index, "IS_SALARY"]].sum()),
            EMI_DEBIT=("DEBIT", lambda x: x[df.loc[x.index, "IS_EMI"]].sum()),
            CREDIT_CARD_PAYMENT=("DEBIT", lambda x: x[df.loc[x.index, "IS_CREDIT_CARD"]].sum()),
            INVESTMENT=("DEBIT", lambda x: x[df.loc[x.index, "IS_INVESTMENT"]].sum()),
            BANK_CHARGES=("DEBIT", lambda x: x[df.loc[x.index, "SPEND_CATEGORY"].eq("Bank Charges")].sum()),
            BOUNCE_COUNT=("IS_BOUNCE", "sum"),
            RETURN_CHARGE_COUNT=("IS_RETURN_CHARGE", "sum"),
        )
        .reset_index()
    )

    salary_txns = df[df["IS_SALARY"]]
    emi_txns = df[df["IS_EMI"]]
    return_charge_txns = df[df["IS_RETURN_CHARGE"]]
    high_risk_txns = df[df["IS_HIGH_RISK"]]

    if not salary_txns.empty:
        estimated_income = salary_txns.groupby("MONTH")["CREDIT"].sum().mean()
    else:
        estimated_income = df[df["CREDIT"] > 0].groupby("MONTH")["CREDIT"].sum().mean()

    estimated_income = 0 if pd.isna(estimated_income) else estimated_income
    estimated_emi = emi_txns.groupby("MONTH")["DEBIT"].sum().mean() if not emi_txns.empty else 0
    estimated_emi = 0 if pd.isna(estimated_emi) else estimated_emi
    total_credit = df["CREDIT"].sum()
    total_debit = df["DEBIT"].sum()

    result = {
        "estimated_monthly_income": round(float(estimated_income), 2),
        "estimated_existing_emi": round(float(estimated_emi), 2),
        "average_balance": round(float(df["BALANCE"].mean()), 2),
        "minimum_balance": round(float(df["BALANCE"].min()), 2),
        "salary_count": int(len(salary_txns)),
        "emi_count": int(len(emi_txns)),
        "emi_unique_lenders": int(emi_txns["MERCHANT"].nunique()) if not emi_txns.empty else 0,
        "bounce_count": int(df["IS_BOUNCE"].sum()),
        "auto_debit_count": int(df["IS_AUTO_DEBIT"].sum()),
        "return_charge_count": int(len(return_charge_txns)),
        "return_charge_amount": round(float(return_charge_txns["DEBIT"].sum()), 2),
        "high_risk_count": int(len(high_risk_txns)),
        "credit_card_payment_amount": round(float(df.loc[df["IS_CREDIT_CARD"], "DEBIT"].sum()), 2),
        "investment_amount": round(float(df.loc[df["IS_INVESTMENT"], "DEBIT"].sum()), 2),
        "total_credit": round(float(total_credit), 2),
        "total_debit": round(float(total_debit), 2),
        "net_cashflow": round(float(total_credit - total_debit), 2),
    }
    return result, monthly_summary, df


def build_spend_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spend_df = df[df["DEBIT"] > 0].copy()
    category_summary = (
        spend_df.groupby("SPEND_CATEGORY")["DEBIT"]
        .agg(TRANSACTION_COUNT="count", TOTAL_SPEND="sum", AVG_TXN="mean")
        .reset_index()
        .sort_values("TOTAL_SPEND", ascending=False)
    )
    total_spend = category_summary["TOTAL_SPEND"].sum() if not category_summary.empty else 0
    category_summary["SPEND_PERCENT"] = np.where(
        total_spend > 0, (category_summary["TOTAL_SPEND"] / total_spend * 100).round(2), 0
    )

    merchant_summary = (
        spend_df.groupby(["MERCHANT", "SPEND_CATEGORY"])["DEBIT"]
        .agg(TXN_COUNT="count", TOTAL_SPEND="sum", AVG_TXN="mean")
        .reset_index()
        .sort_values("TOTAL_SPEND", ascending=False)
    )
    monthly_category = (
        spend_df.groupby(["MONTH", "SPEND_CATEGORY"])["DEBIT"].sum().reset_index().sort_values(["MONTH", "DEBIT"])
    )
    return category_summary, merchant_summary, monthly_category


def detect_hidden_charges(df: pd.DataFrame) -> pd.DataFrame:
    desc = df["DESCRIPTION"].astype(str).str.upper()
    rows = []
    for category, pattern in CHARGE_PATTERNS.items():
        temp = df[desc.str.contains(pattern, na=False, regex=True) & (df["DEBIT"] > 0)].copy()
        if not temp.empty:
            temp["CHARGE_CATEGORY"] = category
            rows.append(temp)
    if not rows:
        return pd.DataFrame()
    charges_df = pd.concat(rows, ignore_index=True).drop_duplicates()
    charges_df["AVOIDABILITY"] = np.where(charges_df["CHARGE_CATEGORY"].eq("GST on Bank Charges"), "Linked GST", "Usually avoidable")
    return charges_df


def find_charge_source(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["DESCRIPTION_UPPER"] = df["DESCRIPTION"].astype(str).str.upper()
    charges = df[
        df["DESCRIPTION_UPPER"].str.contains(CHARGE_PATTERNS["ACH/NACH/ECS Return Charge"], na=False, regex=True)
    ].copy()
    results = []

    for _, charge in charges.iterrows():
        match = re.search(r"(\d{6})", charge["DESCRIPTION_UPPER"])
        original_date = pd.to_datetime(match.group(1), format="%d%m%y", errors="coerce") if match else pd.NaT
        possible_source = pd.DataFrame()
        if pd.notna(original_date):
            possible_source = df[
                (df["DATE"].between(original_date - pd.Timedelta(days=2), original_date + pd.Timedelta(days=2)))
                & df["DESCRIPTION_UPPER"].str.contains("ACH D|NACH|ECS|MANDATE|EMI|INDIAN CLEARING|LOAN", na=False, regex=True)
                & (df["DEBIT"] > 0)
                & (~df["IS_RETURN_CHARGE"])
            ]

        source = possible_source.sort_values("DATE").iloc[0] if not possible_source.empty else None
        results.append(
            {
                "CHARGE_DATE": charge["DATE"],
                "CHARGE_DESCRIPTION": charge["DESCRIPTION"],
                "CHARGE_AMOUNT": charge["DEBIT"],
                "ORIGINAL_FAILED_DATE": original_date,
                "SOURCE_TRANSACTION": source["DESCRIPTION"] if source is not None else "Not clearly found",
                "SOURCE_DEBIT": source["DEBIT"] if source is not None else 0,
                "SOURCE_BALANCE": source["BALANCE"] if source is not None else 0,
                "EXPLANATION": (
                    f"Bank charged Rs {charge['DEBIT']:,.0f} because an auto-debit around "
                    f"{original_date.date()} appears to have failed."
                    if source is not None and pd.notna(original_date)
                    else "Return charge found, but the original failed transaction was not clearly matched."
                ),
                "HOW_TO_AVOID": "Maintain enough balance before mandate dates, track auto-debits, or cancel unused mandates.",
            }
        )
    return pd.DataFrame(results)


def recurring_payments(df: pd.DataFrame) -> pd.DataFrame:
    debits = df[(df["DEBIT"] > 0) & (~df["IS_RETURN_CHARGE"])].copy()
    if debits.empty:
        return pd.DataFrame()
    debits["AMOUNT_BUCKET"] = (debits["DEBIT"] / 50).round() * 50
    summary = (
        debits.groupby(["MERCHANT", "AMOUNT_BUCKET"]) 
        .agg(TXN_COUNT=("DEBIT", "count"), TOTAL_AMOUNT=("DEBIT", "sum"), AVG_AMOUNT=("DEBIT", "mean"), FIRST_DATE=("DATE", "min"), LAST_DATE=("DATE", "max"))
        .reset_index()
    )
    return summary[(summary["TXN_COUNT"] >= 2) & (summary["TOTAL_AMOUNT"] >= 500)].sort_values("TOTAL_AMOUNT", ascending=False)


def credit_card_analysis(df: pd.DataFrame, monthly_income: float) -> dict:
    cc = df[df["IS_CREDIT_CARD"]].copy()
    monthly = cc.groupby("MONTH")["DEBIT"].sum().reset_index(name="CREDIT_CARD_PAYMENT")
    avg_monthly = monthly["CREDIT_CARD_PAYMENT"].mean() if not monthly.empty else 0
    income_pct = (avg_monthly / monthly_income * 100) if monthly_income > 0 else 0
    return {
        "transactions": cc,
        "monthly": monthly,
        "total": float(cc["DEBIT"].sum()) if not cc.empty else 0,
        "count": int(len(cc)),
        "avg_monthly": float(avg_monthly) if not pd.isna(avg_monthly) else 0,
        "income_pct": float(income_pct),
    }


def investment_analysis(df: pd.DataFrame, monthly_income: float) -> dict:
    inv = df[df["IS_INVESTMENT"]].copy()
    monthly = inv.groupby("MONTH")["DEBIT"].sum().reset_index(name="INVESTMENT")
    avg_monthly = monthly["INVESTMENT"].mean() if not monthly.empty else 0
    investment_rate = (avg_monthly / monthly_income * 100) if monthly_income > 0 else 0
    target_10pct = monthly_income * 0.10
    gap = max(target_10pct - avg_monthly, 0)
    return {
        "transactions": inv,
        "monthly": monthly,
        "total": float(inv["DEBIT"].sum()) if not inv.empty else 0,
        "count": int(len(inv)),
        "avg_monthly": float(avg_monthly) if not pd.isna(avg_monthly) else 0,
        "investment_rate": float(investment_rate),
        "suggested_monthly_gap": float(gap),
    }


def classify_debt_type(description: str) -> Tuple[str, float]:
    text = str(description).upper()
    if re.search(r"CREDIT CARD|CARD PAYMENT|CC PAYMENT|CARDPMT|CRED|ONECARD", text):
        return "Credit Card", 36.0
    if re.search(r"BAJAJ|CONSUMER|FLEXI|PAYLATER|SLICE|SIMPL|LAZYPAY", text):
        return "Consumer / BNPL", 24.0
    if re.search(r"PERSONAL|IDFC|KREDIT|CASHE|EARLYSALARY|MONEYVIEW|NAVI|KISSHT", text):
        return "Personal Loan / NBFC", 18.0
    if re.search(r"CAR|AUTO|VEHICLE|TWO WHEELER", text):
        return "Vehicle Loan", 11.0
    if re.search(r"HOME|HOUSING|MORTGAGE", text):
        return "Home Loan", 9.0
    return "Loan / Mandate", 15.0


def simple_interest_projection(outstanding: float, annual_rate: float, months: int, monthly_payment: float = 0) -> float:
    if outstanding <= 0 or annual_rate <= 0 or months <= 0:
        return 0.0
    monthly_rate = annual_rate / 12 / 100
    balance = outstanding
    interest = 0.0
    payment = monthly_payment if monthly_payment > 0 else calculate_emi(outstanding, annual_rate, months)
    for _ in range(months):
        month_interest = balance * monthly_rate
        interest += month_interest
        balance = max(balance + month_interest - payment, 0)
        if balance <= 0:
            break
    return float(interest)


def safe_float(value, default: float = 0.0) -> float:
    parsed = pd.to_numeric(value, errors="coerce")
    if pd.isna(parsed):
        return default
    return float(parsed)


def safe_int(value, default: int = 0) -> int:
    parsed = pd.to_numeric(value, errors="coerce")
    if pd.isna(parsed):
        return default
    return int(parsed)


def emi_burden_reduction_analysis(
    df: pd.DataFrame,
    monthly_income: float,
    consolidation_rate: float,
    consolidation_tenure: int,
    prepayment_amount: float,
    estimated_remaining_months: int,
    target_foir: float,
    manual_debts: pd.DataFrame | None = None,
) -> dict:
    emi_txns = df[df["IS_EMI"]].copy()
    cc = credit_card_analysis(df, monthly_income)
    month_count = max(df["MONTH"].nunique(), 1)

    rows = []
    if not emi_txns.empty:
        grouped = (
            emi_txns.groupby("MERCHANT")
            .agg(
                TXN_COUNT=("DEBIT", "count"),
                TOTAL_PAID=("DEBIT", "sum"),
                AVG_PAYMENT=("DEBIT", "mean"),
                FIRST_DATE=("DATE", "min"),
                LAST_DATE=("DATE", "max"),
                SAMPLE_DESCRIPTION=("DESCRIPTION", "first"),
            )
            .reset_index()
        )
        for _, row in grouped.iterrows():
            debt_type, assumed_rate = classify_debt_type(row["SAMPLE_DESCRIPTION"])
            monthly_emi = row["TOTAL_PAID"] / month_count
            estimated_outstanding = monthly_emi * estimated_remaining_months
            rows.append(
                {
                    "DEBT_NAME": row["MERCHANT"],
                    "DEBT_TYPE": debt_type,
                    "ASSUMED_RATE": assumed_rate,
                    "MONTHLY_PAYMENT": monthly_emi,
                    "TXN_COUNT": row["TXN_COUNT"],
                    "TOTAL_PAID": row["TOTAL_PAID"],
                    "EST_OUTSTANDING": estimated_outstanding,
                    "FIRST_DATE": row["FIRST_DATE"],
                    "LAST_DATE": row["LAST_DATE"],
                    "SOURCE": "Statement",
                    "PRIORITY_REASON": "High assumed interest" if assumed_rate >= 18 else "Regular EMI burden",
                }
            )

    if cc["avg_monthly"] > 0:
        rows.append(
            {
                "DEBT_NAME": "Detected credit card payments",
                "DEBT_TYPE": "Credit Card",
                "ASSUMED_RATE": 36.0,
                "MONTHLY_PAYMENT": cc["avg_monthly"],
                "TXN_COUNT": cc["count"],
                "TOTAL_PAID": cc["total"],
                "EST_OUTSTANDING": max(cc["avg_monthly"], 0) * 2,
                "FIRST_DATE": cc["transactions"]["DATE"].min() if not cc["transactions"].empty else pd.NaT,
                "LAST_DATE": cc["transactions"]["DATE"].max() if not cc["transactions"].empty else pd.NaT,
                "SOURCE": "Statement",
                "PRIORITY_REASON": "Credit card rollover risk; pay full dues before lower-rate loans",
            }
        )

    if manual_debts is not None and not manual_debts.empty:
        manual = manual_debts.copy()
        for _, row in manual.iterrows():
            name = str(row.get("DEBT_NAME", "")).strip()
            if not name or name.upper() in {"NAN", "NONE"}:
                continue
            outstanding = safe_float(row.get("OUTSTANDING", 0), 0)
            monthly_payment = safe_float(row.get("MONTHLY_PAYMENT", 0), 0)
            rate = safe_float(row.get("INTEREST_RATE", 0), 0)
            remaining_months = safe_int(row.get("REMAINING_MONTHS", estimated_remaining_months), estimated_remaining_months)
            debt_type = str(row.get("DEBT_TYPE", "Manual Loan")).strip() or "Manual Loan"
            if outstanding <= 0 and monthly_payment <= 0:
                continue
            if monthly_payment <= 0 and outstanding > 0:
                monthly_payment = calculate_emi(outstanding, rate, max(remaining_months, 1))
            rows.append(
                {
                    "DEBT_NAME": name,
                    "DEBT_TYPE": debt_type,
                    "ASSUMED_RATE": rate,
                    "MONTHLY_PAYMENT": monthly_payment,
                    "TXN_COUNT": 0,
                    "TOTAL_PAID": 0.0,
                    "EST_OUTSTANDING": outstanding if outstanding > 0 else monthly_payment * remaining_months,
                    "FIRST_DATE": pd.NaT,
                    "LAST_DATE": pd.NaT,
                    "SOURCE": "Manual",
                    "PRIORITY_REASON": "User-entered debt details",
                    "REMAINING_MONTHS": remaining_months,
                }
            )

    loans = pd.DataFrame(rows)
    if loans.empty:
        return {
            "loans": loans,
            "current_emi": 0.0,
            "current_foir": 0.0,
            "target_emi": 0.0,
            "emi_reduction_needed": 0.0,
            "consolidation": {},
            "prepayment": pd.DataFrame(),
            "plan": ["No EMI or credit card payment pattern was detected in the statement."],
            "credit_card_warning": "",
            "avalanche_order": pd.DataFrame(),
            "snowball_order": pd.DataFrame(),
        }

    loans["INTEREST_PRIORITY_SCORE"] = loans["ASSUMED_RATE"] * 2 + loans["MONTHLY_PAYMENT"] / 1000
    if "REMAINING_MONTHS" not in loans.columns:
        loans["REMAINING_MONTHS"] = estimated_remaining_months
    loans["REMAINING_MONTHS"] = (
        pd.to_numeric(loans["REMAINING_MONTHS"], errors="coerce")
        .fillna(estimated_remaining_months)
        .clip(lower=1)
        .astype(int)
    )
    loans["PROJECTED_INTEREST"] = loans.apply(
        lambda row: simple_interest_projection(
            float(row["EST_OUTSTANDING"]),
            float(row["ASSUMED_RATE"]),
            int(row["REMAINING_MONTHS"]),
            float(row["MONTHLY_PAYMENT"]),
        ),
        axis=1,
    )
    loans["AVALANCHE_RANK"] = loans["ASSUMED_RATE"].rank(method="first", ascending=False).astype(int)
    loans["SNOWBALL_RANK"] = loans["EST_OUTSTANDING"].rank(method="first", ascending=True).astype(int)
    loans = loans.sort_values(["INTEREST_PRIORITY_SCORE", "MONTHLY_PAYMENT"], ascending=False).reset_index(drop=True)
    current_emi = float(loans["MONTHLY_PAYMENT"].sum())
    current_foir = (current_emi / monthly_income * 100) if monthly_income > 0 else 0
    target_emi = monthly_income * target_foir / 100 if monthly_income > 0 else 0
    emi_reduction_needed = max(current_emi - target_emi, 0)

    total_outstanding = float(loans["EST_OUTSTANDING"].sum())
    consolidated_emi = calculate_emi(total_outstanding, consolidation_rate, consolidation_tenure)
    consolidation = {
        "estimated_outstanding": total_outstanding,
        "current_monthly_payments": current_emi,
        "consolidated_emi": consolidated_emi,
        "monthly_relief": max(current_emi - consolidated_emi, 0),
        "new_foir": (consolidated_emi / monthly_income * 100) if monthly_income > 0 else 0,
    }

    remaining_prepay = prepayment_amount
    prepay_rows = []
    for _, loan in loans.iterrows():
        payoff = min(remaining_prepay, loan["EST_OUTSTANDING"]) if remaining_prepay > 0 else 0
        emi_cut = loan["MONTHLY_PAYMENT"] if payoff >= loan["EST_OUTSTANDING"] and loan["EST_OUTSTANDING"] > 0 else 0
        prepay_rows.append(
            {
                "DEBT_NAME": loan["DEBT_NAME"],
                "DEBT_TYPE": loan["DEBT_TYPE"],
                "ASSUMED_RATE": loan["ASSUMED_RATE"],
                "EST_OUTSTANDING": loan["EST_OUTSTANDING"],
                "PREPAY_ALLOCATED": payoff,
                "MONTHLY_EMI_REDUCTION": emi_cut,
                "EST_INTEREST_SAVED": simple_interest_projection(payoff, loan["ASSUMED_RATE"], int(loan["REMAINING_MONTHS"]), 0),
                "FOIR_IMPROVEMENT": (emi_cut / monthly_income * 100) if monthly_income > 0 else 0,
            }
        )
        remaining_prepay -= payoff
    prepayment = pd.DataFrame(prepay_rows)

    plan = []
    first = loans.iloc[0]
    plan.append(
        f"Close or reduce '{first['DEBT_NAME']}' first because it has the highest priority score "
        f"({first['DEBT_TYPE']}, assumed rate {first['ASSUMED_RATE']:.1f}%)."
    )
    if emi_reduction_needed > 0:
        plan.append(f"Reduce monthly EMI by about {money(emi_reduction_needed)} to reach {target_foir:.0f}% FOIR.")
    else:
        plan.append(f"Current detected FOIR is already within the {target_foir:.0f}% target.")
    if consolidation["monthly_relief"] > 0:
        plan.append(
            f"Debt consolidation at {consolidation_rate:.1f}% for {consolidation_tenure} months may reduce monthly payments by "
            f"{money(consolidation['monthly_relief'])}, but verify total interest before proceeding."
        )
    if prepayment_amount > 0 and prepayment["MONTHLY_EMI_REDUCTION"].sum() > 0:
        plan.append(f"Using {money(prepayment_amount)} for full closure can reduce EMI by around {money(prepayment['MONTHLY_EMI_REDUCTION'].sum())}.")
    if cc["income_pct"] > 20:
        plan.append("Credit card payments are heavy against income. Avoid card EMI conversion unless the card rate is lower and fees are clear.")
    if not loans.empty:
        avalanche = loans.sort_values(["ASSUMED_RATE", "EST_OUTSTANDING"], ascending=[False, True]).iloc[0]
        snowball = loans.sort_values(["EST_OUTSTANDING", "ASSUMED_RATE"], ascending=[True, False]).iloc[0]
        plan.append(f"Avalanche method: pay extra toward '{avalanche['DEBT_NAME']}' first to reduce interest fastest.")
        plan.append(f"Snowball method: close '{snowball['DEBT_NAME']}' first if the customer needs quick EMI-count reduction.")

    credit_card_warning = ""
    if cc["income_pct"] > 30:
        credit_card_warning = "High credit card payment pressure. Prioritize clearing revolving dues before taking fresh unsecured loans."
    elif cc["total"] > 0:
        credit_card_warning = "Credit card payments detected. Confirm full payment, due date discipline, and no minimum-due rollover."

    return {
        "loans": loans,
        "current_emi": current_emi,
        "current_foir": current_foir,
        "target_emi": target_emi,
        "emi_reduction_needed": emi_reduction_needed,
        "consolidation": consolidation,
        "prepayment": prepayment,
        "plan": plan,
        "credit_card_warning": credit_card_warning,
        "avalanche_order": loans.sort_values(["ASSUMED_RATE", "EST_OUTSTANDING"], ascending=[False, True]).reset_index(drop=True),
        "snowball_order": loans.sort_values(["EST_OUTSTANDING", "ASSUMED_RATE"], ascending=[True, False]).reset_index(drop=True),
    }


def financial_health_insights(df: pd.DataFrame, analysis: dict) -> dict:
    monthly_income = analysis.get("estimated_monthly_income", 0)
    existing_emi = analysis.get("estimated_existing_emi", 0)
    emi_burden_pct = existing_emi / monthly_income * 100 if monthly_income > 0 else 0
    investment = investment_analysis(df, monthly_income)
    credit_card = credit_card_analysis(df, monthly_income)
    charges = detect_hidden_charges(df)
    suspect_amount = df.loc[df["IS_SUSPECT"], "DEBIT"].sum()
    health_insurance_amount = df.loc[df["IS_HEALTH_INSURANCE"], "DEBIT"].sum()
    insights = []

    if emi_burden_pct > 50:
        insights.append("EMI burden is very high. Consider debt consolidation or closing small high-interest loans first.")
    elif emi_burden_pct > 35:
        insights.append("EMI burden is moderate. Fresh borrowing should be limited unless income is stable.")
    else:
        insights.append("EMI burden looks manageable based on detected EMI transactions.")

    if investment["avg_monthly"] <= 0:
        insights.append("No investment transactions found. Start only after emergency balance and EMI discipline are stable.")
    elif investment["investment_rate"] < 10:
        insights.append(f"Average investment rate is {investment['investment_rate']:.1f}%. Consider increasing monthly SIP by around Rs {investment['suggested_monthly_gap']:,.0f}.")
    else:
        insights.append("Investment rate looks healthy against detected income.")

    if credit_card["income_pct"] > 30:
        insights.append("Credit card payments are high compared with income. Review card statements for avoidable discretionary spend.")
    elif credit_card["total"] > 0:
        insights.append("Credit card payments were detected. Check whether dues are paid in full before the due date.")

    if health_insurance_amount <= 0:
        insights.append("No health insurance payment found. Basic health cover can reduce emergency loan dependency.")

    if not charges.empty:
        insights.append(f"Detected Rs {charges['DEBIT'].sum():,.0f} in bank charges. Return/penalty charges are usually the first savings opportunity.")

    if df["IS_SUSPECT"].sum() > 0:
        insights.append(f"Suspicious/high-risk transactions found: {int(df['IS_SUSPECT'].sum())}, amount Rs {suspect_amount:,.0f}. Review before loan approval.")

    return {
        "investment": investment,
        "credit_card": credit_card,
        "health_insurance_amount": float(health_insurance_amount),
        "suspect_amount": float(suspect_amount),
        "suspect_count": int(df["IS_SUSPECT"].sum()),
        "emi_burden_pct": round(float(emi_burden_pct), 2),
        "insights": insights,
    }


def check_eligibility(
    age: int,
    credit_score: int,
    monthly_income: float,
    existing_emi: float,
    requested_loan: float,
    tenure_months: int,
    interest_rate: float,
    bounce_count: int,
    return_charge_count: int,
    high_risk_count: int,
    salary_count: int,
) -> dict:
    new_emi = calculate_emi(requested_loan, interest_rate, tenure_months)
    total_emi = existing_emi + new_emi
    foir = (total_emi / monthly_income * 100) if monthly_income > 0 else 100
    score = 0
    reasons = []
    positives = []

    if 21 <= age <= 58:
        score += 10
        positives.append("Age is within common lending range")
    else:
        reasons.append("Age is outside common lending range")

    if monthly_income >= 25000:
        score += 20
        positives.append("Income is acceptable")
    else:
        reasons.append("Monthly income is low or not clearly detected")

    if credit_score >= 750:
        score += 25
        positives.append("Credit score is strong")
    elif credit_score >= 700:
        score += 15
        reasons.append("Credit score is average")
    elif credit_score >= 650:
        score += 5
        reasons.append("Credit score is weak")
    else:
        reasons.append("Credit score is very low")

    if foir <= 40:
        score += 25
        positives.append("FOIR is healthy")
    elif foir <= 55:
        score += 10
        reasons.append("FOIR is medium")
    else:
        reasons.append("FOIR is high")

    if bounce_count == 0:
        score += 10
        positives.append("No bounce/return transactions found")
    else:
        reasons.append("Bounce/return transactions found")

    if return_charge_count > 0:
        score -= 10
        reasons.append("ACH/NACH/ECS return charges found")

    if salary_count >= 3:
        score += 5
        positives.append("Regular salary credits found")
    elif salary_count > 0:
        score += 2
        reasons.append("Salary credits found but not enough months")
    else:
        reasons.append("No clear salary keyword found")

    if high_risk_count > 0:
        score -= 10
        reasons.append("High-risk transaction keywords found")

    score = max(0, min(score, 100))
    status = "High Approval Chance" if score >= 80 else "Medium Approval Chance" if score >= 55 else "Low Approval Chance"
    return {
        "status": status,
        "score": score,
        "new_emi": round(new_emi, 2),
        "total_emi": round(total_emi, 2),
        "foir": round(foir, 2),
        "positives": positives,
        "reasons": reasons,
    }


def metric_row(items: List[Tuple[str, str]], columns: int = 4) -> None:
    cols = st.columns(columns)
    for i, (label, value) in enumerate(items):
        cols[i % columns].metric(label, value)


def money(value: float) -> str:
    return f"Rs {value:,.0f}"


def show_chart(df: pd.DataFrame, x: str, y: str, title: str) -> None:
    if df.empty:
        return
    if px:
        fig = px.bar(df, x=x, y=y, title=title, text_auto=".2s")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.bar_chart(df.set_index(x)[y])


def main():
    st.set_page_config(page_title="Hidden Charges Analyzer", layout="wide")
    st.title("Hidden Bank Charges, Spend & Loan Eligibility Analyzer")
    st.caption("Upload an HDFC statement to detect bank charges, spending patterns, EMI burden, credit card payments, and investment gaps.")
    st.warning(
        "This is a preliminary analysis only. Final loan approval depends on bank/NBFC policy, bureau report, KYC, income verification, and underwriting."
    )

    with st.sidebar:
        st.header("Loan Details")
        age = st.number_input("Customer Age", 18, 75, 30)
        credit_score = st.number_input("Credit Score", 300, 900, 750)
        requested_loan = st.number_input("Requested Loan Amount", min_value=10000, max_value=10000000, value=300000, step=10000)
        tenure_months = st.selectbox("Tenure Months", [12, 24, 36, 48, 60, 72], index=2)
        interest_rate = st.number_input("Interest Rate %", 5.0, 40.0, 14.0, step=0.5)
        manual_income = st.number_input("Override Monthly Income (optional)", min_value=0, value=0, step=1000)

    uploaded_file = st.file_uploader("Upload HDFC Bank Statement", type=["xls", "xlsx", "csv"])

    if not uploaded_file:
        st.info("Upload your HDFC `.xls`, `.xlsx`, or `.csv` bank statement to begin.")
        st.stop()

    try:
        raw_df = read_statement(uploaded_file)
        df = standardize_statement(raw_df)
        analysis, monthly_summary, tagged_df = analyze_statement(df)
        if manual_income > 0:
            analysis["estimated_monthly_income"] = float(manual_income)

        spend_summary_df, merchant_summary_df, monthly_category_df = build_spend_summary(tagged_df)
        hidden_charges_df = detect_hidden_charges(tagged_df)
        charge_source_df = find_charge_source(tagged_df)
        recurring_df = recurring_payments(tagged_df)
        health = financial_health_insights(tagged_df, analysis)

        result = check_eligibility(
            age=age,
            credit_score=credit_score,
            monthly_income=analysis["estimated_monthly_income"],
            existing_emi=analysis["estimated_existing_emi"],
            requested_loan=requested_loan,
            tenure_months=tenure_months,
            interest_rate=interest_rate,
            bounce_count=analysis["bounce_count"],
            return_charge_count=analysis["return_charge_count"],
            high_risk_count=analysis["high_risk_count"],
            salary_count=analysis["salary_count"],
        )

        tabs = st.tabs(
            [
                "Eligibility",
                "Bank Summary",
                "Where Money Goes",
                "Credit Card",
                "EMI Reduction",
                "Investments",
                "Charges Advisor",
                "Transactions",
                "Monthly",
                "Health",
            ]
        )

        with tabs[0]:
            st.subheader(result["status"])
            metric_row(
                [
                    ("Eligibility Score", f"{result['score']} / 100"),
                    ("New EMI", money(result["new_emi"])),
                    ("Total EMI", money(result["total_emi"])),
                    ("FOIR", f"{result['foir']}%"),
                ]
            )
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Positive Points")
                for item in result["positives"]:
                    st.success(item)
            with c2:
                st.subheader("Risk / Rejection Reasons")
                if result["reasons"]:
                    for item in result["reasons"]:
                        st.error(item)
                else:
                    st.success("No major risk found")

        with tabs[1]:
            st.subheader("Bank Statement Summary")
            metric_row(
                [
                    ("Estimated Monthly Income", money(analysis["estimated_monthly_income"])),
                    ("Existing EMI", money(analysis["estimated_existing_emi"])),
                    ("Average Balance", money(analysis["average_balance"])),
                    ("Minimum Balance", money(analysis["minimum_balance"])),
                    ("Total Credit", money(analysis["total_credit"])),
                    ("Total Debit", money(analysis["total_debit"])),
                    ("Net Cashflow", money(analysis["net_cashflow"])),
                    ("Auto Debits", str(analysis["auto_debit_count"])),
                ],
            )
            st.json(analysis)

        with tabs[2]:
            st.subheader("Where Money Is Going")
            if not spend_summary_df.empty:
                top_category = spend_summary_df.iloc[0]
                total_spend = spend_summary_df["TOTAL_SPEND"].sum()
                debt_like = spend_summary_df[
                    spend_summary_df["SPEND_CATEGORY"].isin(["Loan / EMI", "Credit Card Payment", "Bank Charges"])
                ]["TOTAL_SPEND"].sum()
                reduce_first_categories = [
                    "Credit Card Payment",
                    "Loan / EMI",
                    "Bank Charges",
                    "Gaming / Betting",
                    "Shopping",
                    "Food & Restaurants",
                    "Entertainment",
                    "Subscriptions",
                    "Travel",
                ]
                action_rows = []
                for _, row in spend_summary_df.iterrows():
                    category = row["SPEND_CATEGORY"]
                    amount = float(row["TOTAL_SPEND"])
                    share = float(row["SPEND_PERCENT"])
                    if category == "Credit Card Payment":
                        action = "Clear first"
                        reason = "Card dues can become very costly if only minimum due is paid."
                    elif category == "Loan / EMI":
                        action = "Reduce EMI pressure"
                        reason = "Close high-rate/small loans first to improve FOIR."
                    elif category == "Bank Charges":
                        action = "Stop leakage"
                        reason = "Return, penalty, and minimum-balance charges are usually avoidable."
                    elif category in ["Gaming / Betting", "Entertainment", "Shopping", "Food & Restaurants", "Subscriptions", "Travel"]:
                        action = "Cut spending"
                        reason = "Discretionary spend. Set a monthly cap and reduce by 20-30%."
                    elif category == "Other" and share >= 25:
                        action = "Review manually"
                        reason = "Large unmatched spend. Check top merchants before approving fresh EMI."
                    else:
                        action = "Monitor"
                        reason = "Not the first reduction target unless it is non-essential."
                    action_rows.append(
                        {
                            "PRIORITY": reduce_first_categories.index(category) + 1 if category in reduce_first_categories else 99,
                            "CATEGORY": category,
                            "AMOUNT": amount,
                            "SHARE": share,
                            "ACTION": action,
                            "WHY": reason,
                        }
                    )
                action_plan_df = pd.DataFrame(action_rows).sort_values(["PRIORITY", "AMOUNT"], ascending=[True, False])
                metric_row(
                    [
                        ("Total Debit Outflow", money(total_spend)),
                        ("Debt/Card/Charges", money(debt_like)),
                        ("Top Category Amount", money(top_category["TOTAL_SPEND"])),
                        ("Top Category Share", f"{top_category['SPEND_PERCENT']}%"),
                    ]
                )
                if debt_like / total_spend * 100 >= 30:
                    st.warning("Most reduction should start with credit card payments, EMIs, and avoidable bank charges before cutting normal living expenses.")
                else:
                    st.info("Debt pressure is not dominating total outflow. Focus on the largest discretionary categories and top merchants.")

                st.subheader("Clear / Reduce First")
                st.dataframe(
                    action_plan_df[["CATEGORY", "AMOUNT", "SHARE", "ACTION", "WHY"]].head(12),
                    use_container_width=True,
                )
                show_chart(spend_summary_df.head(12), "SPEND_CATEGORY", "TOTAL_SPEND", "Category-wise Spending")
                st.dataframe(spend_summary_df, use_container_width=True)

                st.subheader("Top Merchants To Review")
                review_merchants = merchant_summary_df[
                    merchant_summary_df["SPEND_CATEGORY"].isin(
                        ["Other", "Shopping", "Food & Restaurants", "Entertainment", "Gaming / Betting", "Subscriptions", "Travel"]
                    )
                ].head(30)
                st.dataframe(review_merchants if not review_merchants.empty else merchant_summary_df.head(30), use_container_width=True)
                show_chart(merchant_summary_df.head(12), "MERCHANT", "TOTAL_SPEND", "Top Merchant Spending")

                st.subheader("Recurring / Repeated Payments")
                if recurring_df.empty:
                    st.success("No repeated payment pattern detected.")
                else:
                    st.info("Review repeated payments first. Cancel unused subscriptions, duplicate mandates, or low-value recurring spends.")
                    st.dataframe(recurring_df.head(30), use_container_width=True)

                st.subheader("Other Category Improvement")
                other = tagged_df[(tagged_df["SPEND_CATEGORY"] == "Other") & (tagged_df["DEBIT"] > 0)]
                other_total = other["DEBIT"].sum()
                other_pct = other_total / spend_summary_df["TOTAL_SPEND"].sum() * 100 if spend_summary_df["TOTAL_SPEND"].sum() > 0 else 0
                st.metric("Other Spend", f"{money(other_total)} ({other_pct:.2f}%)")
                if other_pct >= 25:
                    st.warning("Other category is high. Add merchant keywords for the top unmatched merchants below.")
                st.dataframe(other[["DATE", "DESCRIPTION", "DEBIT", "BALANCE", "MERCHANT"]].sort_values("DEBIT", ascending=False).head(50), use_container_width=True)
            else:
                st.success("No debit spending transactions found.")

        with tabs[3]:
            st.subheader("Credit Card Payment Analysis")
            cc = health["credit_card"]
            metric_row(
                [
                    ("Total Card Payments", money(cc["total"])),
                    ("Card Payment Count", str(cc["count"])),
                    ("Avg Monthly Card Payment", money(cc["avg_monthly"])),
                    ("Avg Card Payment / Income", f"{cc['income_pct']:.2f}%"),
                ]
            )
            if cc["income_pct"] > 30:
                st.warning("Credit card payments are high against detected income. Review card spends, interest, late fees, and conversion-to-EMI offers.")
            elif cc["count"] > 0:
                st.info("Card payments found. Verify dues are paid in full, not minimum due only.")
            else:
                st.success("No credit card payment keywords detected.")
            show_chart(cc["monthly"], "MONTH", "CREDIT_CARD_PAYMENT", "Monthly Credit Card Payments")
            st.dataframe(cc["transactions"][["DATE", "DESCRIPTION", "DEBIT", "BALANCE", "MERCHANT"]], use_container_width=True)

        with tabs[4]:
            st.subheader("EMI Burden Reduction")
            st.caption("This uses detected EMI and credit-card payment patterns. Add actual loan balances only if you know them.")

            c1, c2, c3, c4 = st.columns(4)
            target_foir = c1.slider("Target FOIR", 25, 55, 40, format="%d%%")
            prepayment_amount = c2.number_input("Money Available To Close Debt", min_value=0, value=50000, step=5000)
            estimated_remaining_months = c3.slider("Assume Remaining Months", 3, 84, 18)
            consolidation_rate = c4.number_input("Consolidation Rate %", 7.0, 36.0, 13.0, step=0.5)
            consolidation_tenure = st.select_slider("Consolidation Tenure Months", options=[12, 24, 36, 48, 60, 72, 84], value=48)

            with st.expander("Optional: Add Actual Loan Or Card Balance"):
                manual_debts = st.data_editor(
                    pd.DataFrame(
                        [
                            {
                                "DEBT_NAME": "",
                                "DEBT_TYPE": "Personal Loan",
                                "OUTSTANDING": 0,
                                "MONTHLY_PAYMENT": 0,
                                "INTEREST_RATE": 18.0,
                                "REMAINING_MONTHS": 24,
                            }
                        ]
                    ),
                    num_rows="dynamic",
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "DEBT_NAME": st.column_config.TextColumn("Loan / Card Name"),
                        "DEBT_TYPE": st.column_config.SelectboxColumn(
                            "Debt Type",
                            options=[
                                "Credit Card",
                                "Personal Loan",
                                "Consumer / BNPL",
                                "Vehicle Loan",
                                "Home Loan",
                                "Gold Loan",
                                "Education Loan",
                                "Other",
                            ],
                        ),
                        "OUTSTANDING": st.column_config.NumberColumn("Outstanding Balance", min_value=0, step=5000),
                        "MONTHLY_PAYMENT": st.column_config.NumberColumn("Monthly EMI / Card Payment", min_value=0, step=500),
                        "INTEREST_RATE": st.column_config.NumberColumn("Interest Rate %", min_value=0.0, max_value=60.0, step=0.5),
                        "REMAINING_MONTHS": st.column_config.NumberColumn("Remaining Months", min_value=1, max_value=360, step=1),
                    },
                )

            emi_reduction = emi_burden_reduction_analysis(
                tagged_df,
                analysis["estimated_monthly_income"],
                consolidation_rate,
                consolidation_tenure,
                prepayment_amount,
                estimated_remaining_months,
                target_foir,
                manual_debts,
            )

            metric_row(
                [
                    ("Detected Monthly EMI Pressure", money(emi_reduction["current_emi"])),
                    ("Current Detected FOIR", f"{emi_reduction['current_foir']:.2f}%"),
                    ("Target EMI at FOIR Goal", money(emi_reduction["target_emi"])),
                    ("Monthly Reduction Needed", money(emi_reduction["emi_reduction_needed"])),
                ]
            )

            st.subheader("What To Clear First")
            for item in emi_reduction["plan"]:
                if "Credit card" in item or "Close or reduce" in item:
                    st.warning(item)
                else:
                    st.info(item)

            if emi_reduction["credit_card_warning"]:
                st.error(emi_reduction["credit_card_warning"])

            st.subheader("Detected Debt Priority")
            loans = emi_reduction["loans"]
            if loans.empty:
                st.success("No EMI or credit card payment pattern detected.")
            else:
                display_loans = loans.copy()
                for col in ["MONTHLY_PAYMENT", "TOTAL_PAID", "EST_OUTSTANDING", "PROJECTED_INTEREST"]:
                    display_loans[col] = display_loans[col].round(2)
                st.dataframe(
                    display_loans[
                        [
                            "DEBT_NAME",
                            "DEBT_TYPE",
                            "SOURCE",
                            "ASSUMED_RATE",
                            "MONTHLY_PAYMENT",
                            "EST_OUTSTANDING",
                            "PROJECTED_INTEREST",
                            "AVALANCHE_RANK",
                            "SNOWBALL_RANK",
                            "TXN_COUNT",
                            "PRIORITY_REASON",
                        ]
                    ],
                    use_container_width=True,
                )
                show_chart(loans.head(10), "DEBT_NAME", "MONTHLY_PAYMENT", "Detected Monthly Debt Pressure")

            st.subheader("Should Customer Consolidate Debt?")
            consolidation = emi_reduction["consolidation"]
            if consolidation:
                metric_row(
                    [
                        ("Estimated Outstanding", money(consolidation["estimated_outstanding"])),
                        ("Current Payments", money(consolidation["current_monthly_payments"])),
                        ("Consolidated EMI", money(consolidation["consolidated_emi"])),
                        ("Monthly Relief", money(consolidation["monthly_relief"])),
                    ]
                )
                if consolidation["monthly_relief"] > 0:
                    st.success(
                        f"At {consolidation_rate:.1f}% for {consolidation_tenure} months, FOIR may improve to "
                        f"{consolidation['new_foir']:.2f}%."
                    )
                    st.caption("Use consolidation only when the new rate is lower than card/personal-loan rates and the customer will not take fresh card debt again.")
                else:
                    st.warning("Consolidation does not reduce monthly burden under these assumptions. Try longer tenure or lower rate.")

            st.subheader("If Customer Pays Extra Now")
            prepayment = emi_reduction["prepayment"]
            if prepayment.empty:
                st.info("Enter an amount above to calculate which loan/card should be closed first.")
            else:
                metric_row(
                    [
                        ("Prepayment Amount", money(prepayment_amount)),
                        ("EMI Reduction", money(prepayment["MONTHLY_EMI_REDUCTION"].sum())),
                        ("FOIR Improvement", f"{prepayment['FOIR_IMPROVEMENT'].sum():.2f}%"),
                        ("Post-Prepay FOIR", f"{max(emi_reduction['current_foir'] - prepayment['FOIR_IMPROVEMENT'].sum(), 0):.2f}%"),
                    ]
                )
                st.dataframe(prepayment.round(2), use_container_width=True)
                if "EST_INTEREST_SAVED" in prepayment.columns:
                    st.success(f"Estimated interest saved from this prepayment allocation: {money(prepayment['EST_INTEREST_SAVED'].sum())}.")

            st.subheader("FOIR Improvement Plan")
            if emi_reduction["emi_reduction_needed"] <= 0:
                st.success("Detected FOIR is already inside target. Keep bounce-free repayment history and avoid new EMI conversions.")
            else:
                st.write(f"Goal: reduce EMI by {money(emi_reduction['emi_reduction_needed'])} per month.")
                st.write("Recommended order: credit card rollover or card EMI first, then consumer/NBFC loans, then regular personal loans, then secured low-rate loans.")
                st.write("Do not close a low-rate secured loan before clearing high-rate card or BNPL debt unless there is a bank-specific approval reason.")

            st.subheader("Avalanche vs Snowball Closure Order")
            if emi_reduction["avalanche_order"].empty:
                st.info("No debt rows available for closure-order comparison.")
            else:
                c1, c2 = st.columns(2)
                with c1:
                    st.caption("Avalanche: highest interest first")
                    st.dataframe(
                        emi_reduction["avalanche_order"][
                            ["DEBT_NAME", "DEBT_TYPE", "ASSUMED_RATE", "EST_OUTSTANDING", "MONTHLY_PAYMENT"]
                        ].head(10),
                        use_container_width=True,
                    )
                with c2:
                    st.caption("Snowball: smallest balance first")
                    st.dataframe(
                        emi_reduction["snowball_order"][
                            ["DEBT_NAME", "DEBT_TYPE", "ASSUMED_RATE", "EST_OUTSTANDING", "MONTHLY_PAYMENT"]
                        ].head(10),
                        use_container_width=True,
                    )

            action_plan = pd.DataFrame(
                {
                    "STEP": range(1, len(emi_reduction["plan"]) + 1),
                    "ACTION": emi_reduction["plan"],
                }
            )
            st.download_button(
                "Download EMI Reduction Action Plan",
                data=action_plan.to_csv(index=False).encode("utf-8"),
                file_name="emi_reduction_action_plan.csv",
                mime="text/csv",
            )

        with tabs[5]:
            st.subheader("Investment Analysis")
            inv = health["investment"]
            metric_row(
                [
                    ("Total Investments", money(inv["total"])),
                    ("Investment Transactions", str(inv["count"])),
                    ("Avg Monthly Investment", money(inv["avg_monthly"])),
                    ("Investment Rate", f"{inv['investment_rate']:.2f}%"),
                ]
            )
            if inv["avg_monthly"] <= 0:
                st.info("No investment transaction keywords detected. Consider starting small SIP/RD only after emergency funds and EMI discipline.")
            elif inv["investment_rate"] < 10:
                st.warning(f"Investment rate is below 10% of income. Approx monthly gap to 10%: {money(inv['suggested_monthly_gap'])}.")
            else:
                st.success("Investment rate looks healthy against detected income.")
            show_chart(inv["monthly"], "MONTH", "INVESTMENT", "Monthly Investments")
            st.dataframe(inv["transactions"][["DATE", "DESCRIPTION", "DEBIT", "BALANCE", "MERCHANT"]], use_container_width=True)

        with tabs[6]:
            st.subheader("Charges Advisor")
            if hidden_charges_df.empty:
                st.success("No GST or unnecessary bank charges detected.")
            else:
                charges_summary = (
                    hidden_charges_df.groupby(["CHARGE_CATEGORY", "AVOIDABILITY"])["DEBIT"]
                    .agg(COUNT="count", TOTAL_AMOUNT="sum")
                    .reset_index()
                    .sort_values("TOTAL_AMOUNT", ascending=False)
                )
                metric_row(
                    [
                        ("Total Charges", money(hidden_charges_df["DEBIT"].sum())),
                        ("Charge Transactions", str(len(hidden_charges_df))),
                        ("Usually Avoidable", money(hidden_charges_df.loc[hidden_charges_df["AVOIDABILITY"].eq("Usually avoidable"), "DEBIT"].sum())),
                        ("GST on Charges", money(hidden_charges_df.loc[hidden_charges_df["CHARGE_CATEGORY"].eq("GST on Bank Charges"), "DEBIT"].sum())),
                    ]
                )
                st.dataframe(charges_summary, use_container_width=True)
                show_chart(charges_summary, "CHARGE_CATEGORY", "TOTAL_AMOUNT", "Charge Category Summary")
                st.subheader("Charge Source Trace")
                if charge_source_df.empty:
                    st.info("No return-charge source trace found.")
                else:
                    st.dataframe(charge_source_df, use_container_width=True)
                st.subheader("All Charge Transactions")
                st.dataframe(hidden_charges_df[["DATE", "DESCRIPTION", "DEBIT", "BALANCE", "CHARGE_CATEGORY", "AVOIDABILITY"]], use_container_width=True)

        with tabs[7]:
            st.subheader("Analyzed Transactions")
            display_cols = [
                "DATE",
                "DESCRIPTION",
                "DEBIT",
                "CREDIT",
                "BALANCE",
                "SPEND_CATEGORY",
                "MERCHANT",
                "PAYMENT_APP",
                "IS_SALARY",
                "IS_EMI",
                "IS_CREDIT_CARD",
                "IS_INVESTMENT",
                "IS_RETURN_CHARGE",
                "IS_HIGH_RISK",
            ]
            st.dataframe(tagged_df[display_cols], use_container_width=True)
            csv = tagged_df.to_csv(index=False).encode("utf-8")
            st.download_button("Download Analyzed Transactions CSV", data=csv, file_name="analyzed_transactions.csv", mime="text/csv")

        with tabs[8]:
            st.subheader("Monthly Summary")
            st.dataframe(monthly_summary, use_container_width=True)
            show_chart(monthly_summary, "MONTH", "TOTAL_DEBIT", "Monthly Debits")
            st.subheader("Monthly Category Detail")
            st.dataframe(monthly_category_df, use_container_width=True)

        with tabs[9]:
            st.subheader("Financial Health Insights")
            metric_row(
                [
                    ("EMI Burden", f"{health['emi_burden_pct']}%"),
                    ("Health Insurance", money(health["health_insurance_amount"])),
                    ("Suspicious Txns", str(health["suspect_count"])),
                    ("Suspicious Amount", money(health["suspect_amount"])),
                ]
            )
            for item in health["insights"]:
                if "high" in item.lower() or "Suspicious" in item or "charges" in item:
                    st.warning(item)
                elif "No health insurance" in item or "No investment" in item:
                    st.info(item)
                else:
                    st.success(item)

            st.subheader("Health Insurance Transactions")
            st.dataframe(tagged_df[tagged_df["IS_HEALTH_INSURANCE"]][["DATE", "DESCRIPTION", "DEBIT", "BALANCE"]], use_container_width=True)
            st.subheader("Suspicious / High-Risk Transactions")
            st.dataframe(tagged_df[tagged_df["IS_SUSPECT"]][["DATE", "DESCRIPTION", "DEBIT", "CREDIT", "BALANCE"]], use_container_width=True)

    except Exception as exc:
        st.error(f"Error reading statement: {exc}")



if __name__ == '__main__':
    main()


import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import IsolationForest

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Financial Reconciliation System",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Financial Reconciliation System")

st.write(
    "Upload two bank transaction files "
    "to automatically reconcile transactions."
)

# --------------------------------
# 2. Upload Bank Files
# --------------------------------

st.sidebar.header("Upload Bank Files")

file_a = st.sidebar.file_uploader(
    "Upload Bank A CSV",
    type=["csv"]
)

file_b = st.sidebar.file_uploader(
    "Upload Bank B CSV",
    type=["csv"]
)

# --------------------------------
# 3. Reconciliation Function
# --------------------------------

def reconcile(bank_a, bank_b):

    required_columns = [
        'transaction_id',
        'date',
        'amount',
        'sender',
        'receiver',
        'status'
    ]

    for name, df in [('Bank A', bank_a), ('Bank B', bank_b)]:

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"{name} is missing columns: {missing_columns}"
            )

    bank_a = bank_a.copy()
    bank_b = bank_b.copy()

    # Clean text columns
    text_columns = [
        'transaction_id',
        'sender',
        'receiver',
        'status'
    ]

    for col in text_columns:
        bank_a[col] = (
            bank_a[col].astype('string').str.strip().str.upper()
        )
        bank_b[col] = (
            bank_b[col].astype('string').str.strip().str.upper()
        )

    # Convert dates and amounts
    for df in [bank_a, bank_b]:

        df['date'] = pd.to_datetime(
            df['date'], errors='coerce'
        )

        df['amount'] = pd.to_numeric(
            df['amount'], errors='coerce'
        )

    # Validate records
    for name, df in [('Bank A', bank_a), ('Bank B', bank_b)]:

        invalid = (
            df['transaction_id'].isna() |
            df['transaction_id'].eq('') |
            df['date'].isna() |
            df['amount'].isna() |
            (df['amount'] <= 0) |
            df['sender'].isna() |
            df['sender'].eq('') |
            df['receiver'].isna() |
            df['receiver'].eq('')
        )

        if invalid.any():
            raise ValueError(
                f"{name} contains {invalid.sum()} invalid records. "
                "Please correct them before reconciliation."
            )

        if df['transaction_id'].duplicated().any():
            raise ValueError(
                f"{name} contains duplicate transaction IDs. "
                "Resolve duplicates before reconciliation."
            )

    # --------------------------------
    # 4. Match Bank Transactions
    # --------------------------------

    result = pd.merge(
        bank_a,
        bank_b,
        on='transaction_id',
        how='outer',
        suffixes=('_bank_a', '_bank_b'),
        indicator=True,
        validate='one_to_one'
    )

    # Calculate amount difference
    result['amount_difference'] = (
        result['amount_bank_a'] -
        result['amount_bank_b']
    )

    # Check date mismatch
    result['date_mismatch'] = (
        (result['_merge'] == 'both') &
        (result['date_bank_a'] != result['date_bank_b'])
    )

    # Determine reconciliation status
    def get_status(row):

        if row['_merge'] == 'left_only':
            return 'Missing in Bank B'

        elif row['_merge'] == 'right_only':
            return 'Missing in Bank A'

        elif row['amount_bank_a'] != row['amount_bank_b']:
            return 'Amount Mismatch'

        elif row['date_mismatch']:
            return 'Date Mismatch'

        else:
            return 'Matched'

    result['reconciliation_status'] = result.apply(
        get_status,
        axis=1
    )

    return result


# --------------------------------
# 5. Process Uploaded Files
# --------------------------------

if file_a is not None and file_b is not None:

    try:

        bank_a = pd.read_csv(file_a)
        bank_b = pd.read_csv(file_b)

        st.success("Both files uploaded successfully!")

        st.subheader("Uploaded Transaction Data")

        col1, col2 = st.columns(2)

        with col1:
            st.write("Bank A")
            st.dataframe(bank_a.head())

        with col2:
            st.write("Bank B")
            st.dataframe(bank_b.head())

        # Run reconciliation
        results = reconcile(bank_a, bank_b)

        # --------------------------------
        # 6. Reconciliation Summary
        # --------------------------------

        st.subheader("Reconciliation Summary")

        counts = results[
            'reconciliation_status'
        ].value_counts()

        matched = int(counts.get('Matched', 0))
        exceptions_count = len(results) - matched

        total = len(results)

        match_rate = (
            matched / total * 100
            if total > 0 else 0
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", total)
        col2.metric("Matched", matched)
        col3.metric("Exceptions", exceptions_count)
        col4.metric("Match Rate", f"{match_rate:.2f}%")

        # --------------------------------
        # 7. Reconciliation Results
        # --------------------------------

        st.subheader("Reconciliation Results")

        st.dataframe(
            results,
            use_container_width=True
        )

        # --------------------------------
        # 8. Exception Report
        # --------------------------------

        st.subheader("Exception Report")

        exceptions = results[
            results['reconciliation_status'] != 'Matched'
        ]

        st.dataframe(
            exceptions,
            use_container_width=True
        )

        # --------------------------------
        # 9. Transaction Status Chart
        # --------------------------------

        st.subheader("Transaction Status Chart")

        st.bar_chart(counts)

        # --------------------------------
        # 10. Machine Learning Anomaly Detection
        # --------------------------------

        st.subheader("Machine Learning Anomaly Detection")

        if len(results) >= 20:

            ml_data = results[
                ['amount_bank_a', 'amount_bank_b']
            ].copy()

            ml_data['amount_for_ml'] = (
                ml_data['amount_bank_a'].fillna(
                    ml_data['amount_bank_b']
                )
            )

            model = IsolationForest(
                n_estimators=100,
                contamination=0.03,
                random_state=42
            )

            results['ml_prediction'] = model.fit_predict(
                ml_data[['amount_for_ml']]
            )

            results['anomaly_status'] = (
                results['ml_prediction'].map({
                    1: 'Normal',
                    -1: 'Potential Anomaly'
                })
            )

            anomalies = results[
                results['anomaly_status'] == 'Potential Anomaly'
            ]

            st.metric(
                "Potential Anomalies",
                len(anomalies)
            )

            st.dataframe(
                anomalies,
                use_container_width=True
            )

            st.caption(
                "Anomaly flags are model-generated indicators, "
                "not proof of fraud."
            )

        else:

            st.info(
                "At least 20 reconciled records are required "
                "for this demonstration anomaly model."
            )

        # --------------------------------
        # 11. Download Reports
        # --------------------------------

        st.subheader("Download Reports")

        csv = results.to_csv(
            index=False
        ).encode('utf-8')

        st.download_button(
            label="Download Reconciliation Report",
            data=csv,
            file_name="reconciliation_report.csv",
            mime="text/csv"
        )

        exception_csv = exceptions.to_csv(
            index=False
        ).encode('utf-8')

        st.download_button(
            label="Download Exception Report",
            data=exception_csv,
            file_name="exception_report.csv",
            mime="text/csv"
        )

        st.success(
            "Reconciliation completed successfully!"
        )

    except Exception as e:

        st.error(f"Error: {e}")

else:

    st.info(
        "Please upload both Bank A and Bank B CSV files "
        "using the sidebar."
    )
 

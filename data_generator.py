import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

PAYERS = ['UnitedHealth', 'Anthem', 'Aetna', 'Cigna', 'Humana', 'BlueCross', 'Medicaid', 'Medicare']
CLAIM_TYPES = ['Inpatient', 'Outpatient', 'Emergency', 'Preventive', 'Specialist', 'Lab', 'Radiology', 'Surgery']
DEPARTMENTS = ['Cardiology', 'Oncology', 'Orthopedics', 'Neurology', 'Pediatrics', 'Radiology', 'Emergency', 'ICU']
DIAGNOSIS_CODES = ['Z00.00', 'I10', 'E11.9', 'M54.5', 'J06.9', 'K21.0', 'F41.1', 'N39.0', 'G43.909', 'R05']
DENIAL_REASONS = [
    'Missing prior authorization',
    'Duplicate claim',
    'Non-covered service',
    'Exceeded benefit limit',
    'Invalid diagnosis code',
    'Missing documentation',
    'Out-of-network provider',
    'Billing code mismatch',
    'Patient not eligible',
    'Timely filing exceeded'
]
STATUSES = ['Approved', 'Denied', 'Pending', 'Under Review', 'Appealed']
STATUS_WEIGHTS = [0.62, 0.18, 0.10, 0.06, 0.04]


def generate_claims(n=10000, days_back=180):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=days_back)

    dates = [start_date + timedelta(seconds=random.randint(0, int((end_date - start_date).total_seconds()))) for _ in range(n)]
    dates.sort()

    payers = np.random.choice(PAYERS, n, p=[0.18, 0.15, 0.14, 0.13, 0.12, 0.11, 0.09, 0.08])
    claim_types = np.random.choice(CLAIM_TYPES, n, p=[0.15, 0.25, 0.12, 0.10, 0.14, 0.10, 0.08, 0.06])
    departments = np.random.choice(DEPARTMENTS, n)
    diagnosis = np.random.choice(DIAGNOSIS_CODES, n)
    statuses = np.random.choice(STATUSES, n, p=STATUS_WEIGHTS)

    base_amounts = {
        'Inpatient': (8000, 25000), 'Outpatient': (500, 3000), 'Emergency': (2000, 8000),
        'Preventive': (100, 500), 'Specialist': (300, 1500), 'Lab': (50, 400),
        'Radiology': (200, 1200), 'Surgery': (10000, 50000)
    }

    amounts = []
    for ct in claim_types:
        lo, hi = base_amounts[ct]
        amounts.append(round(np.random.uniform(lo, hi), 2))

    denial_reason_col = []
    for s in statuses:
        if s == 'Denied':
            denial_reason_col.append(random.choice(DENIAL_REASONS))
        else:
            denial_reason_col.append('')

    prior_auth = np.random.choice([0, 1], n, p=[0.25, 0.75])
    proc_days = np.random.randint(1, 45, n)
    prev_denials = np.random.randint(0, 5, n)
    doc_complete = np.random.choice([0, 1], n, p=[0.15, 0.85])
    in_network = np.random.choice([0, 1], n, p=[0.12, 0.88])

    claim_ids = [f'CLM-{str(i+10000).zfill(6)}' for i in range(n)]

    df = pd.DataFrame({
        'claim_id': claim_ids,
        'date': dates,
        'payer': payers,
        'claim_type': claim_types,
        'department': departments,
        'diagnosis_code': diagnosis,
        'amount': amounts,
        'status': statuses,
        'denial_reason': denial_reason_col,
        'prior_auth': prior_auth,
        'processing_days': proc_days,
        'previous_denials': prev_denials,
        'documentation_complete': doc_complete,
        'in_network': in_network,
    })

    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.to_period('M').astype(str)
    df['week'] = df['date'].dt.to_period('W').astype(str)
    df['is_denied'] = (df['status'] == 'Denied').astype(int)
    df['revenue_at_risk'] = df.apply(lambda r: r['amount'] if r['status'] in ['Denied', 'Under Review', 'Appealed'] else 0, axis=1)

    return df


def generate_live_claim():
    payer = random.choice(PAYERS)
    claim_type = random.choice(CLAIM_TYPES)
    department = random.choice(DEPARTMENTS)
    base_amounts = {
        'Inpatient': (8000, 25000), 'Outpatient': (500, 3000), 'Emergency': (2000, 8000),
        'Preventive': (100, 500), 'Specialist': (300, 1500), 'Lab': (50, 400),
        'Radiology': (200, 1200), 'Surgery': (10000, 50000)
    }
    lo, hi = base_amounts[claim_type]
    amount = round(np.random.uniform(lo, hi), 2)
    prior_auth = random.choice([0, 1])
    doc_complete = random.choice([0, 1])
    in_network = random.choice([0, 1])
    prev_denials = random.randint(0, 4)
    proc_days = random.randint(1, 30)

    return {
        'claim_id': f'CLM-LIVE-{random.randint(10000,99999)}',
        'payer': payer,
        'claim_type': claim_type,
        'department': department,
        'amount': amount,
        'prior_auth': prior_auth,
        'documentation_complete': doc_complete,
        'in_network': in_network,
        'previous_denials': prev_denials,
        'processing_days': proc_days,
        'diagnosis_code': random.choice(DIAGNOSIS_CODES),
        'date': datetime.now()
    }

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

FEATURES = ['prior_auth', 'processing_days', 'previous_denials', 'documentation_complete', 'in_network', 'amount_scaled', 'payer_enc', 'claim_type_enc', 'department_enc']

FEATURE_DESCRIPTIONS = {
    'prior_auth': 'Prior Authorization',
    'processing_days': 'Processing Days',
    'previous_denials': 'Previous Denials',
    'documentation_complete': 'Documentation Complete',
    'in_network': 'In-Network Provider',
    'amount_scaled': 'Claim Amount',
    'payer_enc': 'Payer',
    'claim_type_enc': 'Claim Type',
    'department_enc': 'Department'
}

class DenialRiskModel:
    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, class_weight='balanced')
        self.payer_enc = LabelEncoder()
        self.claim_type_enc = LabelEncoder()
        self.dept_enc = LabelEncoder()
        self.trained = False
        self.feature_importances_ = None
        self.auc_score = None

    def prepare_features(self, df):
        X = df.copy()
        X['amount_scaled'] = X['amount'] / 10000.0
        X['payer_enc'] = self.payer_enc.transform(X['payer'])
        X['claim_type_enc'] = self.claim_type_enc.transform(X['claim_type'])
        X['department_enc'] = self.dept_enc.transform(X['department'])
        return X[FEATURES]

    def train(self, df):
        X = df.copy()
        X['amount_scaled'] = X['amount'] / 10000.0
        self.payer_enc.fit(X['payer'])
        self.claim_type_enc.fit(X['claim_type'])
        self.dept_enc.fit(X['department'])
        X['payer_enc'] = self.payer_enc.transform(X['payer'])
        X['claim_type_enc'] = self.claim_type_enc.transform(X['claim_type'])
        X['department_enc'] = self.dept_enc.transform(X['department'])

        X_train, X_test, y_train, y_test = train_test_split(X[FEATURES], X['is_denied'], test_size=0.2, random_state=42)
        self.model.fit(X_train, y_train)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        self.auc_score = round(roc_auc_score(y_test, y_pred_proba), 3)
        self.feature_importances_ = dict(zip([FEATURE_DESCRIPTIONS[f] for f in FEATURES], self.model.feature_importances_))
        self.trained = True
        return self.auc_score

    def predict_single(self, claim_dict):
        row = pd.DataFrame([claim_dict])
        row['amount_scaled'] = row['amount'] / 10000.0
        try:
            row['payer_enc'] = self.payer_enc.transform(row['payer'])
            row['claim_type_enc'] = self.claim_type_enc.transform(row['claim_type'])
            row['department_enc'] = self.dept_enc.transform(row['department'])
        except:
            row['payer_enc'] = 0
            row['claim_type_enc'] = 0
            row['department_enc'] = 0

        proba = self.model.predict_proba(row[FEATURES])[0][1]
        risk_pct = round(proba * 100, 1)

        if risk_pct >= 60:
            risk_level = 'HIGH'
            color = '#ff4444'
        elif risk_pct >= 35:
            risk_level = 'MEDIUM'
            color = '#ffaa00'
        else:
            risk_level = 'LOW'
            color = '#39ffa0'

        top_risks = []
        if not claim_dict.get('prior_auth', 1):
            top_risks.append('Missing prior authorization')
        if not claim_dict.get('documentation_complete', 1):
            top_risks.append('Incomplete documentation')
        if not claim_dict.get('in_network', 1):
            top_risks.append('Out-of-network provider')
        if claim_dict.get('previous_denials', 0) >= 2:
            top_risks.append(f"High previous denial history ({claim_dict['previous_denials']} prior denials)")
        if claim_dict.get('processing_days', 0) > 30:
            top_risks.append('Extended processing time — timely filing risk')
        if claim_dict.get('amount', 0) > 20000:
            top_risks.append('High-value claim requires additional review')

        if not top_risks:
            top_risks.append('Low risk profile — claim appears complete and valid')

        return {
            'risk_pct': risk_pct,
            'risk_level': risk_level,
            'color': color,
            'top_risks': top_risks[:3],
            'proba': proba
        }

    def predict_batch(self, df):
        X = self.prepare_features(df)
        return self.model.predict_proba(X)[:, 1]

    def get_feature_importance(self):
        if not self.feature_importances_:
            return {}
        sorted_fi = dict(sorted(self.feature_importances_.items(), key=lambda x: x[1], reverse=True))
        return sorted_fi

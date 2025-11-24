# compas_audit.py
# Requires: pip install aif360 pandas scikit-learn matplotlib seaborn

from aif360.datasets import CompasDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing import EqOddsPostprocessing
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# 1. Load COMPAS dataset provided by AIF360
dataset_orig = CompasDataset()  # uses AIF360's prepared dataset

# Define privileged/unprivileged groups (race: white privileged)
privileged_groups = [{'race': 1}]   # AIF360 codes: race=1 for White
unprivileged_groups = [{'race': 0}] # Non-white

# 2. Quick stats
orig_metric = BinaryLabelDatasetMetric(dataset_orig,
                                       unprivileged_groups=unprivileged_groups,
                                       privileged_groups=privileged_groups)
print("Original dataset stats")
print("Base rate (favorable label) difference:", orig_metric.mean_difference())

# 3. Prepare training/test split
dataset_orig_train, dataset_orig_test = dataset_orig.split([0.7], shuffle=True)

# 4. Train a baseline classifier (logistic regression) on raw features
X_train = dataset_orig_train.features
y_train = dataset_orig_train.labels.ravel()
X_test = dataset_orig_test.features
y_test = dataset_orig_test.labels.ravel()

clf = LogisticRegression(max_iter=1000, solver='liblinear')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)

# Wrap predictions in a BinaryLabelDataset for AIF360 metrics
dataset_pred = dataset_orig_test.copy(deepcopy=True)
dataset_pred.labels = y_pred.reshape(-1,1)

# 5. Compute classification fairness metrics
class_metric = ClassificationMetric(dataset_orig_test, dataset_pred,
                                    unprivileged_groups=unprivileged_groups,
                                    privileged_groups=privileged_groups)
print("False positive rate (privileged):", class_metric.false_positive_rate(privileged=True))
print("False positive rate (unprivileged):", class_metric.false_positive_rate(privileged=False))
print("FPR difference (unpriv - priv):", 
      class_metric.false_positive_rate(privileged=False) - class_metric.false_positive_rate(privileged=True))
print("Accuracy:", accuracy_score(y_test, y_pred))

# 6. Visualize FPR by group
fpr_priv = class_metric.false_positive_rate(privileged=True)
fpr_unpriv = class_metric.false_positive_rate(privileged=False)

plt.bar(['Privileged (White)', 'Unprivileged (Non-white)'], [fpr_priv, fpr_unpriv])
plt.ylabel('False Positive Rate')
plt.title('FPR by Race Group (Baseline Model)')
plt.ylim(0, 1)
plt.show()

# 7. Apply a simple mitigation: Reweighing (preprocessing)
RW = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
dataset_transf_train = RW.fit_transform(dataset_orig_train)

clf2 = LogisticRegression(max_iter=1000, solver='liblinear')
clf2.fit(dataset_transf_train.features, dataset_transf_train.labels.ravel(), 
         sample_weight=dataset_transf_train.instance_weights)
y_pred2 = clf2.predict(X_test)

dataset_pred2 = dataset_orig_test.copy(deepcopy=True)
dataset_pred2.labels = y_pred2.reshape(-1,1)

class_metric2 = ClassificationMetric(dataset_orig_test, dataset_pred2,
                                     unprivileged_groups=unprivileged_groups,
                                     privileged_groups=privileged_groups)
print("Post-reweighing FPR difference:", 
      class_metric2.false_positive_rate(privileged=False) - class_metric2.false_positive_rate(privileged=True))
print("Post-reweighing Accuracy:", accuracy_score(y_test, y_pred2))

# 8. Plot comparison
fpr2_priv = class_metric2.false_positive_rate(privileged=True)
fpr2_unpriv = class_metric2.false_positive_rate(privileged=False)

df = pd.DataFrame({
    'group': ['Privileged', 'Unprivileged'],
    'baseline_fpr': [fpr_priv, fpr_unpriv],
    'reweigh_fpr': [fpr2_priv, fpr2_unpriv]
})

df_melt = df.melt(id_vars='group', var_name='method', value_name='fpr')
plt.figure(figsize=(6,4))
for method, grp in df_melt.groupby('method'):
    plt.plot(grp['group'], grp['fpr'], marker='o', label=method)
plt.ylabel('False Positive Rate')
plt.title('FPR: Baseline vs Reweighing')
plt.legend()
plt.ylim(0,1)
plt.show()



"""
SmartLoan - Model Comparison + Confusion Matrix + ROC Curve
Run from inside smart_loan-main/:
    python model_comparison.py
Outputs saved to: research_outputs/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from xgboost import XGBClassifier
import os

os.makedirs("research_outputs", exist_ok=True)

print("=" * 65)
print("   SmartLoan — Model Comparison & Research Evaluation")
print("=" * 65)

# ── LOAD & PREPROCESS ──
df = pd.read_csv("loan_data.csv")
print(f"\n Dataset: {df.shape[0]} rows, {df.shape[1]} columns")
print(f" Class Distribution:\n{df['loan_status'].value_counts()}")

cat_cols = ['person_gender','person_education','person_home_ownership',
            'loan_intent','previous_loan_defaults_on_file']
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop('loan_status', axis=1)
y = df['loan_status']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\n Train: {len(X_train)} | Test: {len(X_test)}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── MODELS ──
models = {
    "Logistic Regression":  LogisticRegression(max_iter=500, random_state=42),
    "Naive Bayes":          GaussianNB(),
    "K-Nearest Neighbors":  KNeighborsClassifier(n_neighbors=5),
    "Decision Tree":        DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":        RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":    GradientBoostingClassifier(n_estimators=100, random_state=42),
    "XGBoost":              XGBClassifier(n_estimators=100, random_state=42,
                                          use_label_encoder=False, eval_metric='logloss'),
}
scale_models = {"Logistic Regression","K-Nearest Neighbors","Naive Bayes"}

# ── TRAIN & EVALUATE ──
results = []
roc_data = {}
trained_models = {}

print("\n Training models...\n" + "-"*65)
for name, mdl in models.items():
    Xtr = X_train_sc if name in scale_models else X_train
    Xte = X_test_sc  if name in scale_models else X_test
    mdl.fit(Xtr, y_train)
    y_pred = mdl.predict(Xte)
    y_prob = mdl.predict_proba(Xte)[:,1]
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    results.append({"Model":name,"Accuracy":round(acc*100,2),
                    "Precision":round(prec*100,2),"Recall":round(rec*100,2),
                    "F1-Score":round(f1*100,2),"AUC-ROC":round(roc_auc*100,2)})
    roc_data[name] = (fpr, tpr, roc_auc)
    trained_models[name] = (mdl, Xte, y_pred)
    print(f" {name:<22} | Acc:{acc*100:.2f}% | Prec:{prec*100:.2f}% | Rec:{rec*100:.2f}% | F1:{f1*100:.2f}% | AUC:{roc_auc*100:.2f}%")

results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
results_df.to_csv("research_outputs/model_comparison_table.csv", index=False)
print(f"\n Saved: research_outputs/model_comparison_table.csv")

# ══════════════════════════════════════════════════
# CHART 1: MODEL COMPARISON BAR CHART
# ══════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(15, 7))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

metrics = ['Accuracy','Precision','Recall','F1-Score','AUC-ROC']
metric_colors = ['#00d4a0','#3b82f6','#f59e0b','#ef4444','#a855f7']
x = np.arange(len(results_df))
w = 0.14

for i,(metric,color) in enumerate(zip(metrics,metric_colors)):
    bars = ax.bar(x + i*w, results_df[metric], w, label=metric,
                  color=color, alpha=0.85, edgecolor='white', linewidth=0.3)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.3, f'{h:.1f}',
                ha='center', va='bottom', fontsize=6, color='white', fontweight='bold')

ax.set_xlabel('Model', color='white', fontsize=13, labelpad=10)
ax.set_ylabel('Score (%)', color='white', fontsize=13)
ax.set_title('SmartLoan — Model Comparison (All Metrics)',
             color='white', fontsize=16, fontweight='bold', pad=15)
ax.set_xticks(x + w*2)
ax.set_xticklabels(results_df['Model'], color='white', fontsize=10, rotation=15, ha='right')
ax.set_ylim(50, 108)
ax.tick_params(colors='white')
ax.spines[:].set_color('#30363d')
ax.legend(loc='lower right', facecolor='#161b22', edgecolor='#30363d',
          labelcolor='white', fontsize=10)
ax.grid(axis='y', color='#30363d', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.savefig("research_outputs/01_model_comparison.png", dpi=150,
            facecolor='#0d1117', bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/01_model_comparison.png")

# ══════════════════════════════════════════════════
# CHART 2: ROC CURVE — ALL MODELS
# ══════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10,8))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

roc_colors=['#00d4a0','#3b82f6','#f59e0b','#ef4444','#a855f7','#06b6d4','#f97316']
for (name,(fpr,tpr,ra)),color in zip(roc_data.items(),roc_colors):
    lw = 3.0 if name=="XGBoost" else 1.8
    ls = '-' if name=="XGBoost" else '--'
    ax.plot(fpr,tpr,color=color,lw=lw,linestyle=ls,label=f'{name} (AUC={ra:.3f})')

ax.plot([0,1],[0,1],'w--',lw=1,alpha=0.4,label='Random (AUC=0.500)')
ax.fill_between([0,1],[0,1],alpha=0.05,color='white')
ax.set_xlim([0,1]); ax.set_ylim([0,1.05])
ax.set_xlabel('False Positive Rate',color='white',fontsize=13)
ax.set_ylabel('True Positive Rate',color='white',fontsize=13)
ax.set_title('ROC Curve — SmartLoan Model Comparison',
             color='white',fontsize=15,fontweight='bold',pad=15)
ax.tick_params(colors='white')
ax.spines[:].set_color('#30363d')
ax.legend(loc='lower right',facecolor='#161b22',edgecolor='#30363d',
          labelcolor='white',fontsize=9)
ax.grid(color='#30363d',linestyle='--',alpha=0.4)
plt.tight_layout()
plt.savefig("research_outputs/02_roc_curve.png",dpi=150,facecolor='#0d1117',bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/02_roc_curve.png")

# ══════════════════════════════════════════════════
# CHART 3: CONFUSION MATRIX — XGBOOST (LARGE)
# ══════════════════════════════════════════════════
mdl_xgb, Xte_xgb, y_pred_xgb = trained_models["XGBoost"]
cm = confusion_matrix(y_test, y_pred_xgb)
tn,fp,fn,tp = cm.ravel()

fig, ax = plt.subplots(figsize=(9,7))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#0d1117')

# Custom colored heatmap
cm_norm = cm.astype(float)/cm.max()
cell_colors = np.array([['#1e3a5f','#7f1d1d'],['#14532d','#1e3a5f']])
for i in range(2):
    for j in range(2):
        color = '#16a34a' if i==j else '#dc2626'
        ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=True,color=color,alpha=0.3))
        ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=32,
                fontweight='bold',color='white')
        pct = cm[i,j]/cm.sum()*100
        ax.text(j,i+0.25,f'({pct:.1f}%)',ha='center',va='center',fontsize=12,color='#94a3b8')

labels_cm = ['Rejected (0)','Approved (1)']
ax.set_xticks([0,1]); ax.set_yticks([0,1])
ax.set_xticklabels(labels_cm,color='white',fontsize=13)
ax.set_yticklabels(labels_cm,color='white',fontsize=13)
ax.set_xlabel('Predicted Label',color='white',fontsize=14,labelpad=12)
ax.set_ylabel('Actual Label',color='white',fontsize=14,labelpad=12)
ax.set_title('Confusion Matrix — XGBoost (SmartLoan)',
             color='white',fontsize=16,fontweight='bold',pad=20)
ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.5,1.5)
ax.tick_params(colors='white')
ax.spines[:].set_color('#30363d')

# Stats below
acc  = accuracy_score(y_test,y_pred_xgb)
prec = precision_score(y_test,y_pred_xgb,zero_division=0)
rec  = recall_score(y_test,y_pred_xgb,zero_division=0)
f1   = f1_score(y_test,y_pred_xgb,zero_division=0)

stats_text = (f"TP={tp}   FP={fp}   FN={fn}   TN={tn}   |   "
              f"Accuracy={acc*100:.2f}%   Precision={prec*100:.2f}%   "
              f"Recall={rec*100:.2f}%   F1={f1*100:.2f}%")
fig.text(0.5,0.02,stats_text,ha='center',color='#00d4a0',fontsize=10,fontweight='bold')

plt.tight_layout(rect=[0,0.06,1,1])
plt.savefig("research_outputs/03_confusion_matrix_xgboost.png",
            dpi=150,facecolor='#0d1117',bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/03_confusion_matrix_xgboost.png")

# ══════════════════════════════════════════════════
# CHART 4: CONFUSION MATRIX GRID — ALL MODELS
# ══════════════════════════════════════════════════
fig, axes = plt.subplots(2, 4, figsize=(24,11))
fig.patch.set_facecolor('#0d1117')
axes = axes.flatten()

for idx,(name,(mdl,Xte,yp)) in enumerate(trained_models.items()):
    ax = axes[idx]
    ax.set_facecolor('#161b22')
    cm_i = confusion_matrix(y_test, yp)
    for i in range(2):
        for j in range(2):
            color = '#166534' if i==j else '#7f1d1d'
            ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=True,color=color,alpha=0.5))
            ax.text(j,i,str(cm_i[i,j]),ha='center',va='center',fontsize=20,
                    fontweight='bold',color='white')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['Rejected','Approved'],color='white',fontsize=9)
    ax.set_yticklabels(['Rejected','Approved'],color='white',fontsize=9,rotation=90,va='center')
    f1_i = f1_score(y_test, yp, zero_division=0)
    acc_i = accuracy_score(y_test, yp)
    title_color = '#00d4a0' if name=='XGBoost' else 'white'
    ax.set_title(f'{name}\nAcc:{acc_i*100:.1f}% | F1:{f1_i*100:.1f}%',
                 color=title_color,fontsize=10,fontweight='bold',pad=8)
    ax.set_xlim(-0.5,1.5); ax.set_ylim(-0.5,1.5)
    ax.tick_params(colors='white')
    ax.spines[:].set_color('#30363d')

# Hide last subplot if odd number
axes[-1].set_visible(False)
fig.suptitle('Confusion Matrix — All Models (SmartLoan)',
             color='white',fontsize=16,fontweight='bold',y=1.01)
plt.tight_layout()
plt.savefig("research_outputs/04_confusion_matrix_all_models.png",
            dpi=130,facecolor='#0d1117',bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/04_confusion_matrix_all_models.png")

# ══════════════════════════════════════════════════
# CHART 5: F1 SCORE RANKING BAR
# ══════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10,6))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')
sorted_df = results_df.sort_values("F1-Score")
bar_cols = ['#00d4a0' if m=='XGBoost' else '#3b82f6' for m in sorted_df['Model']]
bars = ax.barh(sorted_df['Model'], sorted_df['F1-Score'], color=bar_cols,
               height=0.6, edgecolor='white', linewidth=0.3)
for bar,val in zip(bars,sorted_df['F1-Score']):
    ax.text(val+0.3,bar.get_y()+bar.get_height()/2,f'{val:.2f}%',
            va='center',fontsize=11,color='white',fontweight='bold')
ax.set_xlabel('F1-Score (%)',color='white',fontsize=13)
ax.set_title('F1-Score Ranking — SmartLoan Models',
             color='white',fontsize=15,fontweight='bold',pad=15)
ax.set_xlim(0,110)
ax.tick_params(colors='white',labelsize=11)
ax.spines[:].set_color('#30363d')
ax.grid(axis='x',color='#30363d',linestyle='--',alpha=0.5)
legend_patches=[mpatches.Patch(color='#00d4a0',label='XGBoost (Best)'),
                mpatches.Patch(color='#3b82f6',label='Other Models')]
ax.legend(handles=legend_patches,facecolor='#161b22',edgecolor='#30363d',
          labelcolor='white',fontsize=10)
plt.tight_layout()
plt.savefig("research_outputs/05_f1_ranking.png",dpi=150,
            facecolor='#0d1117',bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/05_f1_ranking.png")

# ══════════════════════════════════════════════════
# CHART 6: FEATURE IMPORTANCE — XGBOOST
# ══════════════════════════════════════════════════
xgb_model = trained_models["XGBoost"][0]
feat_names = list(X.columns)
importances = xgb_model.feature_importances_
feat_df = pd.DataFrame({'Feature':feat_names,'Importance':importances})
feat_df = feat_df.sort_values('Importance',ascending=True)

fig, ax = plt.subplots(figsize=(10,7))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')
feat_colors = plt.cm.RdYlGn(np.linspace(0.2,0.9,len(feat_df)))
bars = ax.barh(feat_df['Feature'],feat_df['Importance']*100,
               color=feat_colors,height=0.6,edgecolor='white',linewidth=0.3)
for bar,val in zip(bars,feat_df['Importance']*100):
    ax.text(val+0.2,bar.get_y()+bar.get_height()/2,f'{val:.2f}%',
            va='center',fontsize=9,color='white',fontweight='bold')
ax.set_xlabel('Feature Importance (%)',color='white',fontsize=13)
ax.set_title('XGBoost Feature Importance — SmartLoan',
             color='white',fontsize=15,fontweight='bold',pad=15)
ax.tick_params(colors='white',labelsize=10)
ax.spines[:].set_color('#30363d')
ax.grid(axis='x',color='#30363d',linestyle='--',alpha=0.5)
plt.tight_layout()
plt.savefig("research_outputs/06_feature_importance.png",dpi=150,
            facecolor='#0d1117',bbox_inches='tight')
plt.close()
print(" Saved: research_outputs/06_feature_importance.png")

# ══════════════════════════════════════════════════
# PRINT FULL CLASSIFICATION REPORT
# ══════════════════════════════════════════════════
print("\n" + "="*65)
print(" XGBoost — Full Classification Report")
print("="*65)
print(classification_report(y_test, y_pred_xgb,
      target_names=['Rejected','Approved']))

print("\n" + "="*65)
print(" FINAL MODEL COMPARISON TABLE")
print("="*65)
print(results_df.to_string(index=False))

print("\n" + "="*65)
print(" All research outputs saved to: research_outputs/")
print(" Files generated:")
for f in sorted(os.listdir("research_outputs")):
    print(f"   {f}")
print("="*65)

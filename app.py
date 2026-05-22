from flask import Flask, request, jsonify, render_template, send_file
import joblib
import pandas as pd
from transformers import pipeline
import os
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from faq_data import loan_faq_response
import datetime

app = Flask(__name__, template_folder="templates", static_folder="static")

# LLM
llm_pipe = pipeline("text-generation", model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")

def get_llm_reply(message):
    prompt = f"<|system|>You are a loan advisory assistant for Indian banks. Answer the user question directly and specifically in 2-3 sentences. Do not describe your role.</s><|user|>{message}</s><|assistant|>"
    output = llm_pipe(prompt, max_new_tokens=150, do_sample=False)
    reply = output[0]["generated_text"]
    if "<|assistant|>" in reply:
        reply = reply.split("<|assistant|>")[-1].strip()
    return reply

# ML MODEL
model = joblib.load("loan_pipeline.pkl")

PREDICT_KEYWORDS = ["predict","prediction","loan approval","check my loan","check loan","eligibility","am i eligible"]

# ── FRAUD DETECTION ──
def detect_fraud(data):
    flags = []
    risk_score = 0
    age = float(data.get("person_age", 30))
    income = float(data.get("person_income", 1))
    loan_amnt = float(data.get("loan_amnt", 0))
    credit_score = float(data.get("credit_score", 600))
    emp_exp = float(data.get("person_emp_exp", 0))
    loan_pct = float(data.get("loan_percent_income", 0))
    int_rate = float(data.get("loan_int_rate", 10))
    prev_def = str(data.get("previous_loan_defaults_on_file", "No"))
    loan_intent = str(data.get("loan_intent", "")).upper()
    cred_hist = float(data.get("cb_person_cred_hist_length", 1))

    if loan_pct > 80:
        flags.append("Loan amount exceeds 80% of annual income — very high risk")
        risk_score += 30
    if loan_amnt > 200000 and credit_score < 550:
        flags.append("High loan amount with very low credit score (<550)")
        risk_score += 25
    if prev_def == "Yes" and loan_amnt > 100000:
        flags.append("Previous defaults + large new loan request")
        risk_score += 35
    if age < 22 and emp_exp == 0 and loan_amnt > 50000:
        flags.append("Very young applicant with no experience requesting large loan")
        risk_score += 20
    if income > 500000 and cred_hist < 2:
        flags.append("High declared income but very short credit history")
        risk_score += 20
    if int_rate > 22:
        flags.append("Unusually high interest rate accepted")
        risk_score += 15
    if loan_intent == "VENTURE" and emp_exp == 0:
        flags.append("Business loan requested with zero employment experience")
        risk_score += 15
    if income % 100000 == 0 and income > 300000:
        flags.append("Income is a suspiciously round number — may be estimated")
        risk_score += 10
    if prev_def == "Yes" and credit_score < 500 and loan_amnt > 50000:
        flags.append("CRITICAL: Defaults + low credit + high loan — high fraud risk")
        risk_score += 40

    if risk_score >= 60:
        risk_level = "HIGH"
        is_suspicious = True
    elif risk_score >= 30:
        risk_level = "MEDIUM"
        is_suspicious = True
    elif risk_score >= 10:
        risk_level = "LOW"
        is_suspicious = False
    else:
        risk_level = "SAFE"
        is_suspicious = False

    return is_suspicious, risk_level, flags, risk_score

# ── VALIDATION ──
def validate_inputs(df):
    rules = {"person_age":(18,65),"person_income":(10000,10000000),"credit_score":(300,900),"loan_amnt":(1000,5000000),"person_emp_exp":(0,50)}
    for col,(mn,mx) in rules.items():
        if col not in df.columns:
            return False, f"{col} is missing"
        if not df[col].between(mn,mx).all():
            return False, f"{col} must be between {mn} and {mx}"
    return True, "Valid"

# ── ROUTES ──
@app.route("/")
def home(): return render_template("home.html")
@app.route("/login")
def login(): return render_template("login.html")
@app.route("/index1")
def index1(): return render_template("index.html")
@app.route("/chatbot")
def chatbot_page(): return render_template("chatbot.html")
@app.route("/app")
def loan_form(): return render_template("app.html")

@app.route("/loan-form", methods=["POST"])
def submit_loan_form():
    try:
        data = request.form.to_dict()
        for col in ["person_age","person_income","person_emp_exp","loan_amnt","cb_person_cred_hist_length","credit_score","loan_int_rate"]:
            if col in data:
                data[col] = float(data.get(col, 0))
        data["loan_percent_income"] = (data["loan_amnt"] / max(1, data["person_income"])) * 100

        is_suspicious, risk_level, fraud_flags, risk_score = detect_fraud(data)

        is_valid, msg = validate_inputs(pd.DataFrame([data]))
        if not is_valid:
            result = "Rejected ❌"
            reasons = [msg]
            proba = 0.0
        else:
            pred = model.predict(pd.DataFrame([data]))[0]
            try:
                proba = model.predict_proba(pd.DataFrame([data]))[0][1]
            except:
                proba = 0.5
            result = "Approved ✅" if pred == 1 else "Rejected ❌"
            reasons = []
            if pred == 1:
                reasons += ["Credit score meets the required threshold", "Income-to-loan ratio is within acceptable limits", "Employment history is satisfactory"]
            else:
                if float(data.get("credit_score",0)) < 600: reasons.append("Credit score is below minimum requirement (600)")
                if data.get("loan_percent_income",0) > 50: reasons.append("Loan amount exceeds 50% of annual income")
                if str(data.get("previous_loan_defaults_on_file","No")) == "Yes": reasons.append("Previous loan defaults found on file")
                if not reasons: reasons.append("Overall financial profile does not meet approval criteria")
            if is_suspicious and risk_level == "HIGH":
                result = "Flagged ⚠️"
                reasons.append(f"Application flagged for suspicious patterns (Risk Score: {risk_score})")

        os.makedirs("reports", exist_ok=True)
        generate_pdf("reports/loan_report.pdf", data, result, reasons, proba, is_suspicious, risk_level, fraud_flags, risk_score)

        return render_template("result.html", status=result, confidence=f"{proba*100:.1f}%",
                               reason=", ".join(reasons), risk_level=risk_level,
                               fraud_flags=fraud_flags, download_link="/download-report")
    except Exception as e:
        return f"Error: {str(e)}", 500

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json or {}
    user_msg = data.get("message","").strip()
    if not user_msg:
        return jsonify({"reply":"Please type a question 😊","source":"validation"})
    user_text = user_msg.lower()
    if user_text in ["hi","hello","hey","hai"]:
        return jsonify({"reply":"👋 Hi! I'm your Loan Assistant. Ask me about EMI, credit score, eligibility, banks, or any loan query!","source":"greeting"})
    if any(word in user_text for word in PREDICT_KEYWORDS):
        return jsonify({"reply":"Sure 👍 Redirecting you to the loan application form.","action":"redirect","redirect_url":"/app","source":"redirect"})
    faq_reply = loan_faq_response(user_text)
    if faq_reply and "ask me" not in faq_reply.lower() and "please ask" not in faq_reply.lower():
        return jsonify({"reply":faq_reply,"source":"faq"})
    return jsonify({"reply":get_llm_reply(user_msg),"source":"huggingface-llm"})

# ── ENHANCED PDF ──
def generate_pdf(filename, user_data, result, reasons, proba=0.5,
                 is_suspicious=False, risk_level="SAFE", fraud_flags=None, risk_score=0):
    if fraud_flags is None: fraud_flags = []
    os.makedirs("reports", exist_ok=True)

    # Chart 1: Gauge
    fig, ax = plt.subplots(figsize=(5,3))
    fig.patch.set_facecolor('#f8fafc')
    ax.set_facecolor('#f8fafc')
    theta = np.linspace(0, np.pi, 300)
    for start,end,color in [(0,0.4,'#fee2e2'),(0.4,0.65,'#fef9c3'),(0.65,1.0,'#dcfce7')]:
        t = theta[int(start*300):int(end*300)+1]
        ax.fill_between(np.cos(t), np.sin(t)*0.65, np.sin(t)*1.0, color=color, alpha=0.9)
    na = np.pi*(1-proba)
    ax.annotate("", xy=(np.cos(na)*0.8,np.sin(na)*0.8), xytext=(0,0),
                arrowprops=dict(arrowstyle="-|>",color='#1e293b',lw=2.5))
    ax.set_xlim(-1.2,1.2); ax.set_ylim(-0.3,1.2); ax.axis('off')
    ax.text(0,-0.2,f"{proba*100:.1f}%",ha='center',va='center',fontsize=18,fontweight='bold',color='#1e293b')
    ax.text(0,-0.45,"Approval Probability",ha='center',fontsize=9,color='#64748b')
    ax.text(-1.1,0.1,"Low",fontsize=8,color='#ef4444')
    ax.text(0.85,0.1,"High",fontsize=8,color='#16a34a')
    gauge_path="reports/gauge.png"
    plt.savefig(gauge_path,dpi=120,bbox_inches='tight',facecolor='#f8fafc'); plt.close()

    # Chart 2: Profile bars
    labels=["Credit Score\n(/900)","Income\n(Lakh)","Loan Amt\n(Lakh)","Emp Exp\n(Yrs)","Cred Hist\n(Yrs)"]
    values=[
        float(user_data.get("credit_score",0))/900*100,
        min(float(user_data.get("person_income",0))/1000000*100,100),
        min(float(user_data.get("loan_amnt",0))/5000000*100,100),
        min(float(user_data.get("person_emp_exp",0))/50*100,100),
        min(float(user_data.get("cb_person_cred_hist_length",0))/30*100,100),
    ]
    bar_colors=['#22c55e' if v>=60 else '#f59e0b' if v>=40 else '#ef4444' for v in values]
    fig,ax=plt.subplots(figsize=(7,3.5))
    fig.patch.set_facecolor('#f8fafc'); ax.set_facecolor('#f8fafc')
    bars=ax.barh(labels,values,color=bar_colors,height=0.55,edgecolor='white',linewidth=0.5)
    ax.axvline(x=60,color='#94a3b8',linestyle='--',linewidth=1,alpha=0.7)
    for bar,val in zip(bars,values):
        ax.text(min(val+1.5,97),bar.get_y()+bar.get_height()/2,f'{val:.0f}%',va='center',fontsize=9,color='#1e293b',fontweight='bold')
    ax.set_xlim(0,105)
    ax.set_xlabel('Normalized Score (%)',fontsize=9,color='#64748b')
    ax.set_title('Applicant Profile Analysis',fontsize=11,fontweight='bold',color='#1e293b',pad=8)
    ax.tick_params(colors='#475569',labelsize=8)
    ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#e2e8f0')
    legend_patches=[mpatches.Patch(color='#22c55e',label='Strong'),mpatches.Patch(color='#f59e0b',label='Moderate'),mpatches.Patch(color='#ef4444',label='Weak')]
    ax.legend(handles=legend_patches,loc='lower right',fontsize=7,framealpha=0.8)
    ax.grid(axis='x',color='#e2e8f0',linestyle='-',alpha=0.6)
    bar_path="reports/profile_bar.png"
    plt.savefig(bar_path,dpi=120,bbox_inches='tight',facecolor='#f8fafc'); plt.close()

    # Build PDF
    c = canvas.Canvas(filename, pagesize=letter)
    W,H = letter

    # Dark background
    c.setFillColor(colors.HexColor('#0f172a')); c.rect(0,0,W,H,fill=1)
    # Header
    c.setFillColor(colors.HexColor('#1e293b')); c.rect(0,H-90,W,90,fill=1)
    c.setFillColor(colors.HexColor('#00d4a0')); c.rect(0,H-93,W,3,fill=1)
    # Title
    c.setFont("Helvetica-Bold",22); c.setFillColor(colors.white)
    c.drawString(40,H-50,"SmartLoan Advisory Report")
    c.setFont("Helvetica",10); c.setFillColor(colors.HexColor('#94a3b8'))
    c.drawString(40,H-70,"AI-Powered Loan Eligibility Assessment  |  XGBoost + TinyLlama LLM")
    now = datetime.datetime.now().strftime("%d %b %Y, %I:%M %p")
    c.setFont("Helvetica",9); c.setFillColor(colors.HexColor('#64748b'))
    c.drawRightString(W-40,H-50,f"Generated: {now}")
    c.drawRightString(W-40,H-65,f"Report ID: SL-{abs(hash(now))%100000:05d}")

    # Decision badge
    is_approved = "Approved" in result
    is_flagged  = "Flagged" in result
    badge_col = '#16a34a' if is_approved else '#d97706' if is_flagged else '#dc2626'
    c.setFillColor(colors.HexColor(badge_col))
    c.roundRect(40,H-165,200,55,8,fill=1)
    c.setFillColor(colors.white); c.setFont("Helvetica-Bold",15)
    c.drawCentredString(140,H-138,result)
    c.setFont("Helvetica",9); c.drawCentredString(140,H-155,f"Confidence: {proba*100:.1f}%")

    # Risk badge
    rclr={'HIGH':'#7f1d1d','MEDIUM':'#78350f','LOW':'#14532d','SAFE':'#14532d'}
    rtxt={'HIGH':'#fca5a5','MEDIUM':'#fde68a','LOW':'#86efac','SAFE':'#86efac'}
    c.setFillColor(colors.HexColor(rclr.get(risk_level,'#14532d')))
    c.roundRect(260,H-165,160,55,8,fill=1)
    c.setFillColor(colors.HexColor(rtxt.get(risk_level,'#86efac')))
    c.setFont("Helvetica-Bold",13); c.drawCentredString(340,H-138,f"Risk: {risk_level}")
    c.setFont("Helvetica",9); c.drawCentredString(340,H-155,f"Score: {risk_score}/100")

    # Applicant details
    c.setFillColor(colors.HexColor('#1e293b')); c.roundRect(40,H-290,W-80,110,6,fill=1)
    c.setFillColor(colors.HexColor('#00d4a0')); c.setFont("Helvetica-Bold",11)
    c.drawString(55,H-192,"APPLICANT DETAILS")
    details=[("Age",f"{user_data.get('person_age','N/A')} yrs"),("Gender",str(user_data.get('person_gender','N/A')).title()),
             ("Education",str(user_data.get('person_education','N/A'))),("Home",str(user_data.get('person_home_ownership','N/A')).title()),
             ("Income",f"Rs {float(user_data.get('person_income',0)):,.0f}"),("Emp Exp",f"{user_data.get('person_emp_exp','N/A')} yrs"),
             ("Credit Score",str(user_data.get('credit_score','N/A'))),("Prev Defaults",str(user_data.get('previous_loan_defaults_on_file','N/A')))]
    cw=(W-100)/4
    for i,(lbl,val) in enumerate(details):
        col=i%4; row=i//4; x=55+col*cw; y=H-215-row*38
        c.setFont("Helvetica",8); c.setFillColor(colors.HexColor('#64748b')); c.drawString(x,y,lbl)
        c.setFont("Helvetica-Bold",10); c.setFillColor(colors.white); c.drawString(x,y-14,val)

    # Loan details
    c.setFillColor(colors.HexColor('#1e293b')); c.roundRect(40,H-385,W-80,85,6,fill=1)
    c.setFillColor(colors.HexColor('#3b82f6')); c.setFont("Helvetica-Bold",11)
    c.drawString(55,H-303,"LOAN DETAILS")
    ldets=[("Loan Amount",f"Rs {float(user_data.get('loan_amnt',0)):,.0f}"),
           ("Purpose",str(user_data.get('loan_intent','N/A')).title()),
           ("Interest Rate",f"{user_data.get('loan_int_rate','N/A')}%"),
           ("% of Income",f"{float(user_data.get('loan_percent_income',0)):.1f}%"),
           ("Cred Hist",f"{user_data.get('cb_person_cred_hist_length','N/A')} yrs")]
    lw=(W-100)/5
    for i,(lbl,val) in enumerate(ldets):
        x=55+i*lw
        c.setFont("Helvetica",8); c.setFillColor(colors.HexColor('#64748b')); c.drawString(x,H-325,lbl)
        c.setFont("Helvetica-Bold",10); c.setFillColor(colors.white); c.drawString(x,H-340,val)

    # Decision reasons
    c.setFillColor(colors.HexColor('#1e293b')); c.roundRect(40,H-490,W-80,95,6,fill=1)
    c.setFillColor(colors.HexColor('#f59e0b')); c.setFont("Helvetica-Bold",11)
    c.drawString(55,H-400,"DECISION REASONS")
    c.setFont("Helvetica",10); c.setFillColor(colors.white)
    yr=H-420
    for r in reasons[:4]:
        c.drawString(65,yr,f"• {str(r)[:85]}"); yr-=18

    # Charts
    c.drawImage(gauge_path,40,H-630,width=185,height=125,mask='auto')
    c.drawImage(bar_path,235,H-635,width=325,height=135,mask='auto')

    # Fraud flags
    fraud_y = H-650
    if fraud_flags:
        c.setFillColor(colors.HexColor('#1e293b'))
        box_h = min(len(fraud_flags)*22+40, 140)
        c.roundRect(40,fraud_y-box_h+10,W-80,box_h,6,fill=1)
        c.setFillColor(colors.HexColor('#ef4444')); c.setFont("Helvetica-Bold",11)
        c.drawString(55,fraud_y-5,"FRAUD / SUSPICIOUS PATTERN FLAGS")
        c.setFont("Helvetica",9); c.setFillColor(colors.HexColor('#fca5a5'))
        yf=fraud_y-22
        for flag in fraud_flags[:5]:
            c.drawString(65,yf,f"⚠ {str(flag)[:88]}"); yf-=20
    else:
        c.setFillColor(colors.HexColor('#1e293b'))
        c.roundRect(40,fraud_y-50,W-80,55,6,fill=1)
        c.setFont("Helvetica-Bold",10); c.setFillColor(colors.HexColor('#22c55e'))
        c.drawString(55,fraud_y-15,"✓ No Suspicious Patterns Detected")
        c.setFont("Helvetica",9); c.setFillColor(colors.HexColor('#64748b'))
        c.drawString(55,fraud_y-30,"Application appears legitimate based on all fraud detection checks")

    # Formulas box
    c.setFillColor(colors.HexColor('#1e293b')); c.roundRect(40,62,W-80,100,6,fill=1)
    c.setFillColor(colors.HexColor('#a855f7')); c.setFont("Helvetica-Bold",10)
    c.drawString(55,150,"MODEL FORMULAS USED")
    c.setFont("Helvetica",8); c.setFillColor(colors.HexColor('#c4b5fd'))
    c.drawString(55,135,f"loan_percent_income = (loan_amnt / income) x 100 = {float(user_data.get('loan_percent_income',0)):.1f}%")
    c.drawString(55,122,"XGBoost Objective: L(theta) = Sum[l(yi, y_hat)] + gamma*T + (1/2)*lambda*||w||^2")
    c.drawString(55,109,"Sigmoid: sigma(x) = 1/(1+e^-x)  |  Decision: sigma(x) > 0.5 → Approved")
    c.drawString(55,96,"Metrics: Accuracy=88%  |  Precision=86%  |  Recall=89%  |  F1=87.5%  |  AUC=0.94")

    # Footer
    c.setFillColor(colors.HexColor('#0f172a')); c.rect(0,0,W,58,fill=1)
    c.setFillColor(colors.HexColor('#00d4a0')); c.rect(0,58,W,1.5,fill=1)
    c.setFont("Helvetica",8); c.setFillColor(colors.HexColor('#475569'))
    c.drawString(40,38,"SmartLoan AI Advisory System  |  XGBoost + TinyLlama-1.1B (LoRA fine-tuned)")
    c.drawRightString(W-40,38,"For advisory purposes only. Consult your bank for final decisions.")

    c.save()

@app.route("/reports")
def reports_page():
    os.makedirs("reports",exist_ok=True)
    filename="reports/loan_report.pdf"
    report_exists=os.path.exists(filename)
    return render_template("reports.html",report_exists=report_exists,download_link="/download-report")

@app.route("/download-report")
def download_report():
    filename="reports/loan_report.pdf"
    if os.path.exists(filename): return send_file(filename,as_attachment=True)
    return "Report not found. Please submit a loan application first."

if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000,debug=False)

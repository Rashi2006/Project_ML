import pandas as pd
import numpy as np
import pickle
import os
from flask import Flask, request, render_template_string, jsonify

app = Flask(__name__)

# --- PATH LOGIC ---
# BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# MODEL_PATH = os.path.join(BASE_DIR, "model", "rf_model.pkl")

MODEL_PATH = "../model/rf_model.pkl"

def get_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    return None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>CardioPulse AI | Clinical Insights</title>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <script src="https://cdn.plot.ly/plotly-2.24.1.min.js"></script>
    <style>
        :root {
            --bg: #f8fafc;
            --nav: rgba(255, 255, 255, 0.8);
            --card: #ffffff;
            --text: #0f172a;
            --text-muted: #64748b;
            --primary: #4f46e5;
            --primary-glow: rgba(79, 70, 229, 0.15);
            --border: #e2e8f0;
            --accent: #ef4444;
            --success: #10b981;
        }

        [data-theme="dark"] {
            --bg: #020617;
            --nav: rgba(15, 23, 42, 0.9);
            --card: #0f172a;
            --text: #f1f5f9;
            --text-muted: #94a3b8;
            --border: #1e293b;
            --primary: #818cf8;
        }

        * { margin: 0; padding: 0; box-sizing: border-box; font-family: 'Plus Jakarta Sans', sans-serif; }
        body { background: var(--bg); color: var(--text); transition: background 0.4s ease; overflow-x: hidden; }

        nav {
            position: sticky; top: 0; z-index: 1000;
            display: flex; justify-content: space-between; align-items: center;
            padding: 1.25rem 8%; background: var(--nav);
            backdrop-filter: blur(12px); border-bottom: 1px solid var(--border);
            transition: all 0.4s ease;
        }
        .logo { font-size: 1.5rem; font-weight: 800; color: var(--primary); display: flex; align-items: center; gap: 8px; }
        .nav-links { display: flex; gap: 2rem; align-items: center; }
        .nav-links a { text-decoration: none; color: var(--text); font-weight: 600; cursor: pointer; font-size: 0.95rem; }
        .nav-links a:hover { color: var(--primary); }
        .theme-toggle { background: var(--primary-glow); border: 1px solid var(--border); padding: 8px; border-radius: 12px; cursor: pointer; color: var(--text); }

        .container { max-width: 1200px; margin: 3rem auto; padding: 0 2rem; }
        .page { display: none; animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1); }
        .active-page { display: block; }
        @keyframes slideUp { from { opacity: 0; transform: translateY(20px); } to { opacity: 1; transform: translateY(0); } }

        .hero-banner { background: linear-gradient(135deg, var(--primary), #9333ea); border-radius: 32px; padding: 4rem; color: white; margin-bottom: 2rem; position: relative; overflow: hidden; }
        .hero-banner h1 { font-size: 3.5rem; font-weight: 800; letter-spacing: -2px; margin-bottom: 1rem; }
        .hero-banner p { font-size: 1.2rem; opacity: 0.9; max-width: 600px; }
        
        .bento-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1.5rem; margin-top: 2rem; }
        .bento-card { background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 2rem; transition: 0.3s; }
        .bento-card:hover { transform: translateY(-5px); border-color: var(--primary); }
        .span-2 { grid-column: span 2; }
        .chart-box { height: 180px; background: var(--bg); border-radius: 16px; margin-top: 1rem; border: 1px dashed var(--border); display: flex; align-items: center; justify-content: center; }

        .fact-card { background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 2rem; margin-bottom: 1.5rem; display: flex; gap: 20px; align-items: center; }
        .fact-icon { font-size: 2.5rem; background: var(--primary-glow); padding: 15px; border-radius: 20px; }
        .insight-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-top: 30px; }
        .graph-container { background: var(--card); border: 1px solid var(--border); border-radius: 24px; padding: 1.5rem; min-height: 400px; }

        .glass-form { background: var(--card); padding: 3rem; border-radius: 32px; border: 1px solid var(--border); }
        .input-group { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1.5rem; }
        .field { display: flex; flex-direction: column; gap: 0.5rem; }
        .field label { font-size: 0.85rem; font-weight: 700; color: var(--text-muted); }
        
        input, select { padding: 1rem; border-radius: 14px; border: 1px solid var(--border); background: var(--bg); color: var(--text); font-size: 1rem; outline: none; transition: 0.3s; }
        input:focus { border-color: var(--primary); box-shadow: 0 0 0 4px var(--primary-glow); }
        
        /* Error state for textboxes */
        input.invalid { border-color: var(--accent) !important; background: rgba(239, 68, 68, 0.05); }

        .btn-predict { background: var(--primary); color: white; padding: 1.2rem; width: 100%; border-radius: 16px; border: none; font-weight: 700; font-size: 1.1rem; margin-top: 2rem; cursor: pointer; transition: 0.3s; display: flex; justify-content: center; align-items: center; gap: 10px; }
        .btn-predict:hover { filter: brightness(1.1); box-shadow: 0 10px 20px -5px var(--primary-glow); }
        .btn-predict:disabled { background: var(--text-muted); cursor: not-allowed; opacity: 0.7; }

        /* Loader Animation */
        .loader { width: 20px; height: 20px; border: 3px solid #FFF; border-bottom-color: transparent; border-radius: 50%; display: none; animation: rotation 1s linear infinite; }
        @keyframes rotation { 0% { transform: rotate(0deg); } 100% { transform: rotate(360deg); } }

        #resultPanel { margin-top: 2rem; padding: 2rem; border-radius: 24px; text-align: center; display: none; border: 2px solid var(--primary); background: var(--primary-glow); }
        .risk-badge { display: inline-block; padding: 8px 20px; border-radius: 100px; font-weight: 800; margin-bottom: 1rem; }
    </style>
</head>
<body data-theme="light">

    <nav>
        <div class="logo"><span>❤️</span> CardioPulse AI</div>
        <div class="nav-links">
            <a onclick="showPage('home')">Dashboard</a>
            <a onclick="showPage('predict')">Risk Predictor</a>
            <a onclick="showPage('facts')">Facts & Insights</a>
            <button class="theme-toggle" onclick="toggleTheme()">🌓</button>
        </div>
    </nav>

    <div class="container">
        <div id="home" class="page active-page">
            <div class="hero-banner">
                <h1>Heart Disease <br>Intelligence.</h1>
                <p>Advanced Random Forest modeling trained on clinical patient data to detect cardiovascular risks before they manifest.</p>
            </div>
            <div class="bento-grid">
                <div class="bento-card span-2">
                    <h3>Model Architecture</h3>
                    <p style="color: var(--text-muted); margin-top: 0.5rem;">Random Forest (200 Trees)</p>
                    <div class="chart-box">
                        <svg width="200" height="100" viewBox="0 0 200 100">
                            <path d="M10,80 Q50,20 90,50 T180,10" fill="none" stroke="var(--primary)" stroke-width="3"/>
                            <circle cx="180" cy="10" r="5" fill="var(--primary)"/>
                        </svg>
                    </div>
                    <p style="font-size: 0.8rem; margin-top: 1rem;">AUC-ROC: 0.80 | Precision: 0.74</p>
                </div>
                <div class="bento-card">
                    <h3>Test Accuracy</h3>
                    <div style="font-size: 3rem; font-weight: 800; color: var(--primary); margin: 1rem 0;">74%</div>
                    <p style="font-size: 0.8rem; color: var(--text-muted);">Verified on Test Dataset</p>
                </div>
                <div class="bento-card">
                    <h3>Train Accuracy</h3>
                    <div style="font-size: 3rem; font-weight: 800; color: var(--success); margin: 1rem 0;">76%</div>
                    <p style="font-size: 0.8rem; color: var(--text-muted);">Optimal Fit achieved</p>
                </div>
                <div class="bento-card span-2">
                    <h3>Key Insights</h3>
                    <p style="font-size: 0.9rem; color: var(--text-muted); margin-top: 1rem;">
                        Our model prioritizes <b>Systolic Blood Pressure</b> and <b>Age</b> as the most significant predictors of cardiovascular health.
                    </p>
                </div>
                <div class="bento-card span-2" style="background: var(--primary); color: white; border: none;">
                    <h3>Start Diagnostic</h3>
                    <p style="opacity: 0.8; margin-bottom: 1.5rem;">Ready to check a patient's risk profile?</p>
                    <button onclick="showPage('predict')" style="background: white; color: var(--primary); border: none; padding: 10px 20px; border-radius: 10px; font-weight: 700; cursor: pointer;">Predict Now →</button>
                </div>
            </div>
        </div>

        <div id="facts" class="page">
            <h1 style="margin-bottom: 2rem; font-size: 2.5rem;">Heart Intelligence & Facts</h1>
            <div class="fact-card">
                <div class="fact-icon">🥗</div>
                <div>
                    <h3>Lifestyle Impact</h3>
                    <p style="color: var(--text-muted);">80% of premature heart disease and stroke can be prevented through healthy diet and physical activity.</p>
                </div>
            </div>
            <div class="fact-card">
                <div class="fact-icon">💓</div>
                <div>
                    <h3>Silent Killers</h3>
                    <p style="color: var(--text-muted);">High blood pressure is often called a "silent killer" because it typically has no symptoms until significant damage is done.</p>
                </div>
            </div>
            <div class="insight-grid">
                <div class="graph-container">
                    <h3>Age Group Risk Distribution</h3>
                    <div id="ageGraph"></div>
                </div>
                <div class="graph-container">
                    <h3>Critical Risk Factors</h3>
                    <div id="corrGraph"></div>
                </div>
            </div>
        </div>

        <div id="predict" class="page">
            <div class="glass-form">
                <div style="margin-bottom: 2.5rem;">
                    <h2 style="font-size: 2rem;">Patient Risk Profile</h2>
                    <p style="color: var(--text-muted);">Fill in the clinical data accurately for precise prediction.</p>
                </div>
                <form id="cardioForm">
                    <div class="input-group">
                        <div class="field"><label>Age (Years)</label><input type="number" name="age_years" placeholder="18-100" required></div>
                        <div class="field"><label>Gender</label><select name="gender"><option value="1">Male</option><option value="2">Female</option></select></div>
                        <div class="field"><label>Height (cm)</label><input type="number" name="height" placeholder="100-220" required></div>
                        <div class="field"><label>Weight (kg)</label><input type="number" name="weight" placeholder="30-200" required></div>
                        <div class="field"><label>Systolic (ap_hi)</label><input type="number" name="ap_hi" placeholder="70-250" required></div>
                        <div class="field"><label>Diastolic (ap_lo)</label><input type="number" name="ap_lo" placeholder="40-150" required></div>
                        <div class="field"><label>Cholesterol</label><select name="cholesterol"><option value="1">Normal</option><option value="2">High</option><option value="3">V. High</option></select></div>
                        <div class="field"><label>Glucose</label><select name="gluc"><option value="1">Normal</option><option value="2">High</option><option value="3">V. High</option></select></div>
                        <div class="field"><label>Smoking</label><select name="smoke"><option value="0">No</option><option value="1">Yes</option></select></div>
                        <div class="field"><label>Alcohol</label><select name="alco"><option value="0">No</option><option value="1">Yes</option></select></div>
                        <div class="field">
    <label>Physical Activity</label>
    <select name="active">
        <option value="1">Active (Regularly)</option>
        <option value="0">Inactive</option>
    </select>
</div>
                    </div>
                    <button type="submit" class="btn-predict" id="submitBtn">
                        <span id="btnText">Analyze Risk Profile</span>
                        <span class="loader" id="btnLoader"></span>
                    </button>
                </form>
                <div id="resultPanel">
                    <div id="riskLevel" class="risk-badge"></div>
                    <h2 id="riskText" style="margin-bottom: 0.5rem;"></h2>
                    <p id="riskProb" style="color: var(--text-muted); font-weight: 600;"></p>
                    <p id="resultBmi" style="margin-top: 1rem; font-size: 0.9rem;"></p>
                </div>
            </div>
        </div>
    </div>

    <script>
        function showPage(pageId) {
            document.querySelectorAll('.page').forEach(p => p.classList.remove('active-page'));
            document.getElementById(pageId).classList.add('active-page');
            if(pageId === 'facts') setTimeout(renderGraphs, 100);
            window.scrollTo(0,0);
        }

        function toggleTheme() {
            const body = document.body;
            const target = body.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
            body.setAttribute('data-theme', target);
            localStorage.setItem('cardio-theme', target);
            if(document.getElementById('facts').classList.contains('active-page')) renderGraphs();
        }

        const savedTheme = localStorage.getItem('cardio-theme');
        if (savedTheme) document.body.setAttribute('data-theme', savedTheme);

        function renderGraphs() {
            const isDark = document.body.getAttribute('data-theme') === 'dark';
            const bgColor = 'transparent';
            const txtColor = isDark ? '#f1f5f9' : '#0f172a';
            Plotly.newPlot('ageGraph', [{ x: ['Age 30-40', 'Age 40-50', 'Age 50-60'], y: [20, 45, 68], type: 'bar', marker: { color: '#4f46e5' } }], { paper_bgcolor: bgColor, plot_bgcolor: bgColor, font: { color: txtColor }, height: 350 });
            Plotly.newPlot('corrGraph', [{ labels: ['BP', 'Cholesterol', 'Age', 'BMI'], values: [45, 25, 20, 10], type: 'pie', marker: { colors: ['#4f46e5', '#818cf8', '#9333ea', '#ef4444'] } }], { paper_bgcolor: bgColor, plot_bgcolor: bgColor, font: { color: txtColor }, height: 350 });
        }

        document.getElementById('cardioForm').onsubmit = async (e) => {
            e.preventDefault();
            const form = e.target;
            const btn = document.getElementById('submitBtn');
            const btnText = document.getElementById('btnText');
            const loader = document.getElementById('btnLoader');
            const panel = document.getElementById('resultPanel');
            
            const formData = new FormData(form);
            const data = Object.fromEntries(formData.entries());

            // --- CONSTRAINTS VALIDATION ---
            let errors = [];
            form.querySelectorAll('input').forEach(i => i.classList.remove('invalid'));

            if (data.height < 100 || data.height > 220) errors.push("Height (100-220)");
            if (data.weight < 30 || data.weight > 200) errors.push("Weight (30-200)");
            if (data.ap_hi < 70 || data.ap_hi > 250) errors.push("Systolic (70-250)");
            if (data.ap_lo < 40 || data.ap_lo > 150) errors.push("Diastolic (40-150)");
            if (+data.ap_hi <= +data.ap_lo) {
                alert("Systolic BP must be greater than Diastolic BP");
                return;
            }

            if (errors.length > 0) {
                alert("Please correct values in: " + errors.join(", "));
                return;
            }

            // --- LOADING STATE ---
            panel.style.display = 'none';
            btn.disabled = true;
            btnText.innerText = "Analyzing Clinical Data...";
            loader.style.display = "block";

            try {
                const response = await fetch('/predict_api', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(data)
                });
                const res = await response.json();

                // Fake delay to ensure user sees the "Analyzing" process
                setTimeout(() => {
                    btn.disabled = false;
                    btnText.innerText = "Analyze Risk Profile";
                    loader.style.display = "none";
                    
                    panel.style.display = 'block';
                    const riskBadge = document.getElementById('riskLevel');
                    if(res.prediction === "High Risk") {
                        riskBadge.innerText = "Critical Alert";
                        riskBadge.style.background = "rgba(239, 68, 68, 0.1)";
                        riskBadge.style.color = "var(--accent)";
                        document.getElementById('riskText').innerText = "Potential Heart Disease Detected";
                    } else {
                        riskBadge.innerText = "Health Clear";
                        riskBadge.style.background = "rgba(16, 185, 129, 0.1)";
                        riskBadge.style.color = "var(--success)";
                        document.getElementById('riskText').innerText = "Low Cardiovascular Risk";
                    }
                    document.getElementById('riskProb').innerText = "Model Confidence: " + res.probability + "%";
                    document.getElementById('resultBmi').innerText = "Calculated Patient BMI: " + res.bmi;
                    panel.scrollIntoView({behavior: 'smooth'});
                }, 800);

            } catch (err) {
                alert("Error connecting to prediction engine.");
                btn.disabled = false;
                btnText.innerText = "Analyze Risk Profile";
                loader.style.display = "none";
            }
        };
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict_api', methods=['POST'])
def predict():
    model = get_model()
    if not model:
        return jsonify({"error": "Model file not found"})
    try:
        d = request.get_json()
        h_m = float(d['height']) / 100
        bmi = round(float(d['weight']) / (h_m ** 2), 2)
        features = [
            int(d['gender']),
            int(d['height']),
            float(d['weight']),
            int(d['ap_hi']),
            int(d['ap_lo']),
            int(d['cholesterol']),
            int(d['gluc']),
            int(d['smoke']),
            int(d['alco']),
            int(d['active']), # Added this
            int(d['age_years']),
            bmi
        ]
        
        pred = model.predict([features])[0]
        prob = model.predict_proba([features])[0][1] if hasattr(model, "predict_proba") else 0.5
        return jsonify({"prediction": "High Risk" if pred == 1 else "Low Risk", "probability": round(prob*100,2), "bmi": bmi})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == '__main__':
    app.run(debug=True)
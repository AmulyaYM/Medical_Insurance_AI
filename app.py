from flask import Flask, render_template, request, redirect, session
import pickle, numpy as np, sqlite3, os
import pandas as pd
import shap
import matplotlib.pyplot as plt
import hashlib

app = Flask(__name__)
app.secret_key = "secret123"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
columns = pickle.load(open(os.path.join(BASE_DIR, "columns.pkl"), "rb"))

# Dataset
df = pd.read_csv("insurance.csv")

# SHAP
explainer = shap.Explainer(model)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect("users.db")
    conn.execute("CREATE TABLE IF NOT EXISTS users (username TEXT, password TEXT)")
    conn.execute("""
    CREATE TABLE IF NOT EXISTS history (
        username TEXT,
        age REAL,
        bmi REAL,
        children REAL,
        smoker INTEGER,
        prediction REAL
    )
    """)
    conn.close()

init_db()

# ---------------- AUTH ----------------
@app.route("/")
def home():
    return redirect("/login")

@app.route("/login", methods=["GET","POST"])
def login():
    if request.method == "POST":
        user = request.form["username"]
        pwd = hashlib.sha256(request.form["password"].encode()).hexdigest()

        conn = sqlite3.connect("users.db")
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username=? AND password=?", (user,pwd))
        data = cur.fetchone()
        conn.close()

        if data:
            session["user"] = user
            return redirect("/dashboard")
        else:
            return "Invalid login"

    return render_template("login.html")

@app.route("/register", methods=["GET","POST"])
def register():
    if request.method == "POST":
        user = request.form["username"]
        pwd = hashlib.sha256(request.form["password"].encode()).hexdigest()

        conn = sqlite3.connect("users.db")
        conn.execute("INSERT INTO users VALUES (?,?)",(user,pwd))
        conn.commit()
        conn.close()

        return redirect("/login")

    return render_template("register.html")

@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect("/login")

# ---------------- DASHBOARD ----------------
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/login")

    bmi = list(df["bmi"][:30])
    charges = list(df["charges"][:30])

    conn = sqlite3.connect("users.db")
    cur = conn.cursor()
    cur.execute("SELECT * FROM history WHERE username=?", (session["user"],))
    history = cur.fetchall()
    conn.close()

    return render_template("dashboard.html",
                           bmi=bmi,
                           charges=charges,
                           history=history)

# ---------------- PREDICT ----------------
@app.route("/predict", methods=["POST"])
def predict():
    age = float(request.form["age"])
    bmi_val = float(request.form["bmi"])
    children = float(request.form["children"])
    sex = int(request.form["sex"])
    smoker = int(request.form["smoker"])

    data = {
        "age": age,
        "bmi": bmi_val,
        "children": children,
        "sex_male": sex,
        "smoker_yes": smoker,
        "region_northwest": 0,
        "region_southeast": 0,
        "region_southwest": 0
    }

    input_data = np.zeros(len(columns))
    for i, col in enumerate(columns):
        if col in data:
            input_data[i] = data[col]

    prediction = model.predict([input_data])[0]

    # Risk
    if prediction < 10000:
        risk = "Low"
    elif prediction < 30000:
        risk = "Medium"
    else:
        risk = "High"

    # Save history
    conn = sqlite3.connect("users.db")
    conn.execute("INSERT INTO history VALUES (?,?,?,?,?,?)",
                 (session["user"], age, bmi_val, children, smoker, prediction))
    conn.commit()
    conn.close()

    # -------- SHAP --------
    shap_values = explainer(np.array([input_data]))

    plt.figure()
    shap.plots.bar(shap_values, show=False)
    shap_path = os.path.join("static", "shap.png")
    plt.savefig(shap_path, bbox_inches='tight')
    plt.close()

    # -------- TEXT EXPLANATION --------
    top_features = sorted(
        zip(columns, shap_values.values[0]),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    explanation = "Main factors: "
    for f, val in top_features:
        if val > 0:
            explanation += f"{f} increases cost, "
        else:
            explanation += f"{f} reduces cost, "

    bmi_list = list(df["bmi"][:30])
    charges_list = list(df["charges"][:30])

    return render_template("dashboard.html",
                           result=round(prediction,2),
                           risk=risk,
                           bmi=bmi_list,
                           charges=charges_list,
                           shap_img="shap.png",
                           explanation=explanation)

# ---------------- API ----------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.json
    prediction = model.predict([list(data.values())])[0]
    return {"prediction": float(prediction)}

if __name__ == "__main__":
    app.run(debug=True)